FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYOPENGL_PLATFORM=egl \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="8.6;8.9" \
    MAX_JOBS=4 \
    CUDA_NVCC_FLAGS="-allow-unsupported-compiler"

ENV PATH="${CUDA_HOME}/bin:${PATH}" \
    LD_LIBRARY_PATH="${CUDA_HOME}/lib64:/usr/lib64:${LD_LIBRARY_PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git git-lfs wget curl unzip cmake ninja-build pkg-config \
    libglvnd0 libgl1 libglx0 libegl1 libgles2 libglvnd-dev \
    libgl1-mesa-dev libegl1-mesa-dev libgles2-mesa-dev mesa-utils-extra \
    libglib2.0-0 libxrender1 libxrender-dev libxi6 libsm6 libxext6 libxkbcommon-x11-0 \
    libeigen3-dev libcgal-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Install Miniconda + Python 3.10 (matches official Hunyuan3D-2.1 tested environment)
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm -f /tmp/miniconda.sh

ENV PATH="/opt/conda/bin:${PATH}"

RUN conda tos accept --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --channel https://repo.anaconda.com/pkgs/r && \
    conda create -n hy3d python=3.11 -y && \
    conda install -n hy3d -c conda-forge libstdcxx-ng -y && \
    conda clean -afy

ENV PATH="/opt/conda/envs/hy3d/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/conda/envs/hy3d/lib:${LD_LIBRARY_PATH}"

WORKDIR /app

# Fast parallel installer (uv) + PyTorch 2.5.1 + CUDA 12.4
RUN pip install --no-cache-dir uv && \
    uv pip install --python /opt/conda/envs/hy3d/bin/python \
      torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
      --index-url https://download.pytorch.org/whl/cu124

# Clone Hunyuan3D-2.1, remove slow China PyPI mirrors, align numpy==1.26.4 with bpy==4.5.9, skip deepspeed
RUN git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /app/Hunyuan3D-2.1 && \
    sed -i '/mirrors\./d; s/^bpy==4\.0$/bpy==4.5.9/; s/^numpy==1\.24\.4$/numpy==1.26.4/; /^deepspeed$/d' /app/Hunyuan3D-2.1/requirements.txt && \
    uv pip install --python /opt/conda/envs/hy3d/bin/python setuptools wheel cython "numpy==1.26.4" && \
    pip install --no-cache-dir --no-build-isolation basicsr==1.4.2 && \
    uv pip install --python /opt/conda/envs/hy3d/bin/python -r /app/Hunyuan3D-2.1/requirements.txt

# Compile custom CUDA rasterizer and DifferentiableRenderer
RUN cd /app/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer && \
    pip install --no-cache-dir --no-build-isolation -e . && \
    cd /app/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer && \
    bash compile_mesh_painter.sh

# Download RealESRGAN checkpoint + apply official path fixes from Hunyuan3D-2.1 Dockerfile
RUN mkdir -p /app/Hunyuan3D-2.1/hy3dpaint/ckpt && \
    wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
      -P /app/Hunyuan3D-2.1/hy3dpaint/ckpt && \
    cd /app/Hunyuan3D-2.1/hy3dpaint && \
    sed -i 's/self\.multiview_cfg_path = "cfgs\/hunyuan-paint-pbr\.yaml"/self.multiview_cfg_path = "hy3dpaint\/cfgs\/hunyuan-paint-pbr.yaml"/' textureGenPipeline.py && \
    sed -i 's/custom_pipeline = config\.custom_pipeline/custom_pipeline = os.path.join(os.path.dirname(__file__),"..","hunyuanpaintpbr")/' utils/multiview_utils.py

# Serverless runtime + Flux.1-schnell (Text->Image) + B2/S3 upload + mesh utilities
# Note: setuptools<81 required because pytorch_lightning==1.9.5 imports pkg_resources
RUN pip install --no-cache-dir \
    "setuptools<81" runpod boto3 requests sentencepiece protobuf accelerate trimesh fast-simplification

COPY handler.py /app/Hunyuan3D-2.1/handler.py

WORKDIR /app/Hunyuan3D-2.1
CMD ["python", "-u", "handler.py"]
