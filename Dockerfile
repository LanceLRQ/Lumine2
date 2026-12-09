FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive UV_LINK_MODE=copy PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git gcc libc6-dev && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.31 /uv /usr/local/bin/uv
RUN uv venv --python 3.13 --seed /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN uv pip install --python /opt/venv/bin/python \
    --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.12.0+cu130 torchvision==0.27.0+cu130
RUN uv pip install --python /opt/venv/bin/python \
    triton==3.7.0 transformers==5.14.1 tokenizers==0.22.2 \
    flash-linear-attention==0.5.0 fla-core==0.5.0 nvidia-cutlass-dsl==4.8.1 \
    apache-tvm-ffi==0.1.15.post2 cuda-bindings==13.3.1 packaging==26.2 \
    safetensors==0.8.0 Pillow==12.2.0 numpy==2.4.6 fastapi==0.136.3 \
    uvicorn==0.49.0 huggingface-hub==1.24.0 einops==0.8.2 orjson==3.11.9 pytest

# Build FA2 for Ampere when requested. flash-attn 2.8.3 uses the sm_80
# cubin on SM86 and needs a CUDA toolkit in addition to the runtime wheels.
ARG INSTALL_FLASH_ATTN=0
RUN if [ "$INSTALL_FLASH_ATTN" = "1" ]; then \
    curl -L --fail "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb" -o /tmp/cuda-keyring.deb && \
    dpkg -i /tmp/cuda-keyring.deb && apt-get update && \
    apt-get install -y --no-install-recommends g++ cuda-nvcc-13-0 cuda-libraries-dev-13-0 && \
    uv pip install --python /opt/venv/bin/python setuptools wheel ninja && \
    CUDA_HOME=/usr/local/cuda-13.0 FLASH_ATTN_CUDA_ARCHS=80 FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=4 \
    uv pip install --python /opt/venv/bin/python --no-build-isolation flash-attn==2.8.3 && \
    touch /opt/venv/.flash-attn-sm80 && \
    rm -rf /tmp/cuda-keyring.deb /var/lib/apt/lists/*; \
    fi

WORKDIR /app/server
COPY server/ ./
CMD ["python", "-m", "sash.server", "--host", "0.0.0.0", "--port", "8000"]
