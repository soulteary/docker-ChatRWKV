FROM pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel
LABEL org.opencontainers.image.authors="soulteary@gmail.com"

RUN apt-get update && apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir huggingface-hub==2.9.0 nvidia-ml-py==13.620.70
WORKDIR /app
RUN cat > /get-models.py <<EOF
from huggingface_hub import hf_hub_download
title = "RWKV-4-Pile-14B-20230313-ctx8192-test1050"
model_path = hf_hub_download(repo_id="BlinkDL/rwkv-4-pile-14b", filename=f"{title}.pth")
EOF

RUN python /get-models.py && \
    rm -rf /get-models.py && \
    python -m pip install ninja==1.13.2 gradio==6.34.0 && \
    python -m pip install rwkv==0.8.32 tokenizers==0.23.3

RUN git clone https://huggingface.co/spaces/BlinkDL/ChatRWKV-gradio/ ChatRWKV && \
    cd ChatRWKV && git checkout 699bb36437cd15ef8da05c4f392f4ab3ea6be65d
WORKDIR /app/ChatRWKV

COPY docker/webui.py /app/ChatRWKV/app.py
COPY docker/*.mini.py /app/ChatRWKV/
CMD ["python", "/app/ChatRWKV/app.py"]
