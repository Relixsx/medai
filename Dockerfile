# MedAI backend — Hugging Face Spaces (Docker SDK)
FROM python:3.11-slim

# System libraries needed by OpenCV (libgl/libglib) and PyTorch (libgomp)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    USE_LLM_MODEL=false
WORKDIR /home/user/app

# Install CPU-only PyTorch first (the default CUDA build is ~2 GB larger and unused here)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        torch==2.3.1 torchvision==0.18.1 \
        --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the serving dependencies (layer cached unless this file changes)
COPY --chown=user:user requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy the application code + model weights
COPY --chown=user:user . .

# HF Spaces expects the app on port 7860
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
