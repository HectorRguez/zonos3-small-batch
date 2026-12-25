# High-throughput offline batch TTS image for Zyphra/ZONOS3-Small on NVIDIA Hopper (sm_90a) and Blackwell (sm_120)
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ARG ZONOS3_SMALL_COMMIT=afdf4d000d1423b11fca777fa0a9ed2958ef740c

LABEL org.opencontainers.image.source="https://github.com/HectorRguez/zonos3-small-batch" \
      org.opencontainers.image.description="High-throughput offline batch TTS engine for Zyphra/ZONOS3-Small (Hopper sm_90a & Blackwell sm_120)" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/cache/huggingface \
    ZONOS3_CACHE=/cache/zonos3 \
    ZONOS3_NVFP4_CACHE=/cache/zonos3/lm_experts_nvfp4_repacked.safetensors \
    ZONOS3_VOICE_CACHE=/cache/zonos3/voice_cache \
    CUTE_DSL_CACHE_DIR=/cache/cute_dsl \
    QUACK_CACHE_DIR=/cache/quack \
    TRITON_CACHE_DIR=/cache/triton

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates python3.12 python3.12-venv python3.12-dev libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:/opt/venv/bin:${PATH}"

# Pin upstream Zyphra/ZONOS3-Small runtime (CuTe DSL sm_90a kernels, ZAC-1 codec, zyphra-textnorm)
WORKDIR /opt
RUN git init zonos3-small \
    && cd zonos3-small \
    && git remote add origin https://github.com/Zyphra/ZONOS3-Small.git \
    && git fetch --depth 1 origin "${ZONOS3_SMALL_COMMIT}" \
    && git checkout FETCH_HEAD

# Create venv and install PyTorch cu128 + upstream Zyphra/ZONOS3-Small + hf_transfer
RUN uv venv --python 3.12 /opt/venv \
    && uv pip install --python /opt/venv/bin/python \
       --index-url https://download.pytorch.org/whl/cu128 \
       --extra-index-url https://pypi.org/simple \
       --index-strategy unsafe-best-match \
       -e /opt/zonos3-small numpy scipy hf_transfer

# Install zonos3-small-batch
WORKDIR /opt/zonos3-small-batch
COPY pyproject.toml README.md LICENSE ./
COPY zonos3_small_batch ./zonos3_small_batch
RUN uv pip install --python /opt/venv/bin/python --no-deps -e .

RUN mkdir -p /cache/huggingface /cache/zonos3 /cache/cute_dsl /cache/quack /cache/triton /work
VOLUME ["/cache", "/work"]
WORKDIR /work

ENTRYPOINT ["zonos3-small-batch"]
