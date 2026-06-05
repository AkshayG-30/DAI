# DecipherAI Backend — Hugging Face Spaces Docker Configuration
# Space SDK: docker
# Port: 7860 (HF Spaces default)

FROM python:3.11-slim

# Install system dependencies for OpenCV and Tesseract
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (HF Spaces requirement)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /home/user/app

# Install Python dependencies
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY --chown=user . .

# Expose HF Spaces default port
EXPOSE 7860

# Production server — gunicorn with sensible defaults
# - 2 workers (HF Spaces free tier has limited RAM)
# - 120s timeout for model loading on first request
# - Preload app to share models across workers
CMD ["gunicorn", \
     "--bind", "0.0.0.0:7860", \
     "--workers", "2", \
     "--timeout", "120", \
     "--preload", \
     "app:app"]
