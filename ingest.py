import os
import time
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader

load_dotenv()

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME", "voice-rag")

existing_indexes = [idx.name for idx in pc.list_indexes()]
if index_name not in existing_indexes:
    print(f"Creating Pinecone index '{index_name}'...")
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    time.sleep(5)

index = pc.Index(index_name)


def extract_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".docx":
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif ext == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


def ingest_document(file_path: str, client_id: str):
    full_text = extract_text(file_path)
    chunks = [line.strip() for line in full_text.split("\n") if line.strip()]

    vectors = []
    for idx, chunk in enumerate(chunks):
        emb_res = gemini_client.models.embed_content(
            model="gemini-embedding-001",
            contents=chunk,
            config=types.EmbedContentConfig(output_dimensionality=1536),
        )
        vectors.append(
            {
                "id": f"{client_id}_chunk_{idx}",
                "values": emb_res.embeddings[0].values,
                "metadata": {"client_id": client_id, "text": chunk},
            }
        )

    index.upsert(vectors=vectors, namespace=client_id)
    print(f"Successfully uploaded {len(vectors)} chunks for '{client_id}' to Pinecone!")


if __name__ == "__main__":
    ingest_document(r"Data\company_info.txt.docx", client_id="client_001")