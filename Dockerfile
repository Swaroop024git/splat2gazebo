# Optional Docker sandbox blueprint for room-3dgs-sim.
# Note: GPU passthrough inside Docker requires nvidia-container-toolkit on the host.
# Right now on this machine, scripts/sandbox_run.sh uses Bubblewrap (bwrap --unshare-net)
# which isolates the entire pipeline AND accesses the RTX 3060 GPU directly with no extra setup.

FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GZ_SIM_RESOURCE_PATH=/workspace/models:/workspace/worlds:/workspace/outputs

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3-pip curl ca-certificates git \
    libgl1 libglib2.0-0 libgomp1 lsb-release gnupg \
    && curl -sSL https://packages.osrfoundation.org/gazebo.gpg \
       -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
       > /etc/apt/sources.list.d/gazebo-stable.list \
    && apt-get update && apt-get install -y --no-install-recommends gz-harmonic \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml ./
RUN python3.10 -m venv /workspace/.venv \
    && /workspace/.venv/bin/pip install --no-cache-dir --upgrade pip \
    && /workspace/.venv/bin/pip install --no-cache-dir \
       --index-url https://download.pytorch.org/whl/cu121 \
       "torch==2.4.1+cu121" "torchvision==0.19.1+cu121" \
    && /workspace/.venv/bin/pip install --no-cache-dir \
       --extra-index-url https://docs.gsplat.studio/whl/pt24cu121 \
       "gsplat==1.5.1+pt24cu121" "numpy<2" "pycolmap<4.0" \
       opencv-python-headless open3d plyfile trimesh scipy pillow av viser tqdm matplotlib pyyaml

ENV PATH="/workspace/.venv/bin:${PATH}"
COPY scripts ./scripts
COPY models ./models
COPY worlds ./worlds
CMD ["bash"]
