# PyTorch 1.7.1 + CUDA 11.0
FROM pytorch/pytorch:1.7.1-cuda11.0-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive

RUN rm -f /etc/apt/sources.list.d/cuda*.list && \
    apt-get update --fix-missing && \
    apt-get install -y --no-install-recommends \
        git build-essential cmake ninja-build \
        libglib2.0-0 libsm6 libxrender1 libxext6 \
        wget unzip \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY . .

RUN pip install --upgrade pip && \
    pip install \
        opencv-python-headless scipy matplotlib Pillow \
        scikit-image pycocotools tensorboardX cffi easydict pyyaml

# Patch deprecated PyTorch C++ API calls before building
RUN python /workspace/patch_csrc.py /workspace/prune_voc/lib/model/csrc

# Build the patched extensions
#RUN cd /workspace/prune_voc/lib && python setup.py build install 2>&1

WORKDIR /workspace
CMD ["/bin/bash"]