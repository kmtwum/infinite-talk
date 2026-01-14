# ============================================================================
# InfiniteTalk API - Dockerfile
# Optimized for NVIDIA A100 (40GB VRAM)
# ============================================================================

FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# CUDA environment
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# Python settings
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Optimize CUDA for A100
ENV CUDA_VISIBLE_DEVICES=0
ENV TORCH_CUDA_ARCH_LIST="8.0"

# ============================================================================
# System Dependencies
# ============================================================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3.10-distutils \
    python3-pip \
    git \
    wget \
    curl \
    ffmpeg \
    libsndfile1 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# ============================================================================
# PyTorch & CUDA Libraries
# ============================================================================

# Install PyTorch with CUDA 12.1 support
RUN pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Install xformers for optimized attention
RUN pip install -U xformers==0.0.28 --index-url https://download.pytorch.org/whl/cu121

# ============================================================================
# Flash Attention (requires compilation)
# ============================================================================

# Install flash-attn dependencies
RUN pip install ninja psutil packaging wheel

# Install flash attention (pre-built for CUDA 12.1 + PyTorch 2.4)
RUN pip install flash_attn==2.7.4.post1

# ============================================================================
# Application Dependencies
# ============================================================================

WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .

# Install base requirements
RUN pip install --no-cache-dir -r requirements.txt

# Install additional API dependencies
RUN pip install --no-cache-dir \
    fastapi>=0.109.0 \
    uvicorn[standard]>=0.27.0 \
    httpx>=0.27.0 \
    python-multipart>=0.0.9 \
    pydantic>=2.0.0

# Install misaki for Kokoro TTS (if using local TTS)
RUN pip install misaki[en]

# ============================================================================
# Download Models
# ============================================================================

# Install huggingface-cli
RUN pip install --no-cache-dir huggingface_hub

# Create weights directory
RUN mkdir -p weights

# Download Wan2.1-I2V-14B-480P base model
RUN huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P \
    --local-dir ./weights/Wan2.1-I2V-14B-480P

# Download chinese-wav2vec2-base audio encoder
RUN huggingface-cli download TencentGameMate/chinese-wav2vec2-base \
    --local-dir ./weights/chinese-wav2vec2-base

# Download the safetensors model for wav2vec
RUN huggingface-cli download TencentGameMate/chinese-wav2vec2-base \
    model.safetensors --revision refs/pr/1 \
    --local-dir ./weights/chinese-wav2vec2-base

# Download InfiniteTalk weights
RUN huggingface-cli download MeiGen-AI/InfiniteTalk \
    --local-dir ./weights/InfiniteTalk

# ============================================================================
# Copy Application Code
# ============================================================================

COPY . .

# ============================================================================
# Environment Variables for Runtime
# ============================================================================

ENV CKPT_DIR=/app/weights/Wan2.1-I2V-14B-480P
ENV WAV2VEC_DIR=/app/weights/chinese-wav2vec2-base
ENV INFINITETALK_DIR=/app/weights/InfiniteTalk/single/infinitetalk.safetensors
ENV DEFAULT_IMAGE_PATH=/app/examples/single/ref_image.png
ENV OUTPUT_DIR=/app/outputs
ENV TTS_SERVER_URL=http://tts:8000/generate

# Create output directory
RUN mkdir -p /app/outputs

# ============================================================================
# Expose Port & Run
# ============================================================================

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=300s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the API server
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
