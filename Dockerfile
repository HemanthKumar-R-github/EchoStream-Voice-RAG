FROM python:3.12-slim

WORKDIR /app

# Install Linux audio/build tools required by Silero VAD & Pipecat
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your application code
COPY main.py .

# Run the FastAPI/Pipecat server
CMD ["python", "-u", "main.py"]