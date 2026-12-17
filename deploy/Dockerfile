FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install additional dependencies for agents
RUN pip install --no-cache-dir \
    websockets \
    feedparser \
    spacy \
    vaderSentiment \
    torch \
    transformers

# Download spaCy model (small English)
RUN python -m spacy download en_core_web_sm 2>/dev/null || true

# Copy application code
COPY . .

# Create data directory
RUN mkdir -p /app/data

# Set Python path
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default command runs the orchestrator
CMD ["python", "-m", "statscout.agents.orchestrator"]