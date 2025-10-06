# FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

LABEL maintainer="plurinacion"
LABEL repository="transformers"

ENV DEBIAN_FRONTEND=noninteractive

ENV CUDA_HOME=/usr/local/cuda-12.4

RUN apt update && apt install -y software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt update && \
    apt install -y bash \
                   build-essential \
                   git \
                   git-lfs \
                   curl \
                   ca-certificates \
                   vim \
                   python3.12 \
                   python3-pip \
                   python3.12-dev \
                   python3.12-venv && \
    rm -rf /var/lib/apt/lists

WORKDIR /usr/src/

# files
COPY ./src/ ./src/
COPY ./conf/ ./conf/
COPY ./requirements.txt .
#data needs to be mounted

# make sure to use venv
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# pre-install the heavy dependencies (these can later be overridden by the deps from setup.py)
RUN python3.12 -m pip install --no-cache-dir --upgrade pip && \
    python3.12 -m pip install --no-cache-dir \
        torch==2.5.1 \
        torchvision==0.20.1 \
        torchaudio==2.5.1 \
        # --extra-index-url https://download.pytorch.org/whl/cu118 && \
        # --extra-index-url https://download.pytorch.org/whl/cpu && \
        --extra-index-url https://download.pytorch.org/whl/cu124 && \
    python3.12 -m pip install --no-cache-dir -r requirements.txt
RUN python3.12 -m pip install --no-cache-dir pytorch-fast-transformers==0.4.0

CMD ["/bin/bash"]
