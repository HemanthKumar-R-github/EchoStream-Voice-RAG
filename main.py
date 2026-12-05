import os
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from google import genai
from google.genai import types
from pinecone import Pinecone

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.utils import parse_telephony_websocket
from pipecat.serializers.exotel import ExotelFrameSerializer
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

load_dotenv()
app = FastAPI()

# Initialize Gemini & Pinecone clients once at startup
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pinecone_index = pc.Index(os.getenv("PINECONE_INDEX_NAME", "voice-rag"))

# Map Exotel destination numbers to client namespaces
PHONE_TO_CLIENT = {
    "08040270035": "client_001",
    "08037091588": "client_001",
}

@app.get("/")
async def health_check():
    return {"status": "online", "service": "Voice RAG AI Receptionist"}

@app.websocket("/ws")
async def exotel_websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    transport_type, call_data = await parse_telephony_websocket(websocket)
    stream_id = call_data["stream_id"]
    call_id = call_data["call_id"]
    exotel_number = call_data.get("to", "")

    client_id = PHONE_TO_CLIENT.get(exotel_number, "client_001")
    print(f"Incoming Call {call_id} on {exotel_number} -> Tenant: {client_id}")

    serializer = ExotelFrameSerializer(stream_sid=stream_id, call_sid=call_id)
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=serializer,
        ),
    )

    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))

    llm = GoogleLLMService(
        api_key=os.getenv("GEMINI_API_KEY"),
        settings=GoogleLLMService.Settings(
            model="gemini-2.5-flash",
            system_instruction=(
                "You are the phone receptionist for Apex Dental Care. "
                "Always call `search_knowledge_base` before answering any question about "
                "clinic hours, prices, treatments, or policies. "
                "Keep answers strictly to 1 or 2 short spoken sentences. "
                "Never use bullet points, markdown, lists, or emojis."
            ),
        ),
    )

    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        settings=CartesiaTTSService.Settings(
            voice=os.getenv("CARTESIA_VOICE_ID"),
        ),
    )

    # RAG Search Tool for Gemini
    async def search_knowledge_base(params: FunctionCallParams):
        query = params.arguments.get("query", "")
        print(f"[{client_id}] Searching Pinecone for: {query}")

        emb_res = await gemini_client.aio.models.embed_content(
            model="gemini-embedding-001",
            contents=query,
            config=types.EmbedContentConfig(output_dimensionality=1536),
        )
        query_vector = emb_res.embeddings[0].values

        results = pinecone_index.query(
            vector=query_vector,
            top_k=3,
            include_metadata=True,
            namespace=client_id,
        )
        chunks = [match["metadata"]["text"] for match in results["matches"]]
        context_text = "\n".join(chunks) if chunks else "No matching information found."
        print(f"[{client_id}] Retrieved: {context_text}")
        await params.result_callback({"knowledge_base_results": context_text})

    search_schema = FunctionSchema(
        name="search_knowledge_base",
        description="Search the clinic knowledge base for hours, pricing, treatments, and policies.",
        properties={
            "query": {
                "type": "string",
                "description": "The caller's question or keywords.",
            }
        },
        required=["query"],
    )
    tools = ToolsSchema(standard_tools=[search_schema])
    llm.register_function("search_knowledge_base", search_knowledge_base)

    messages = []
    context = LLMContext(messages, tools=tools)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        messages.append(
            {
                "role": "user",
                "content": "A caller just connected. Greet them warmly on behalf of Apex Dental Care and ask how you can help.",
            }
        )
        await task.queue_frames([LLMRunFrame()])

    runner = PipelineRunner()
    await runner.run(task)


if __name__ == "__main__":
    port = int(os.getenv("X_ZOHO_CATALYST_LISTEN_PORT", 8765))
    uvicorn.run(app, host="0.0.0.0", port=port)