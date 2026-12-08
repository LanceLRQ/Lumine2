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

WORKDIR /app/server
COPY server/ ./
CMD ["python", "-m", "sash.server", "--host", "0.0.0.0", "--port", "8000"]
