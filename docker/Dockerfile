FROM nvcr.io/nvidia/pytorch:23.05-py3

ENV DEBIAN_FRONTEND=noninteractive

RUN python -m pip install -U pip setuptools==69.5.1 wheel
RUN python -m pip install addict rich termcolor tqdm yapf==0.40.1 shapely terminaltables mat4py modelindex ninja psutil cython ensemble-boxes
RUN python -m pip install --no-deps mmengine==0.7.4
ENV MMCV_WITH_OPS=1
ENV FORCE_CUDA=1
ENV CUDA_HOME=/usr/local/cuda
ENV MAX_JOBS=4
ENV TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6"
RUN python -m pip install --no-cache-dir \
    --no-build-isolation \
    --no-binary=mmcv \
    --no-deps \
    mmcv==2.0.0
RUN python -c "from mmcv.ops import get_compiling_cuda_version; cuda = get_compiling_cuda_version(); print('MMCV CUDA:', cuda); assert cuda and cuda != 'not available'"
RUN python -m pip install --no-deps mmdet==3.0.0 mmpretrain==1.0.0rc8
RUN python -c "import torch, mmcv, mmengine, mmdet, mmpretrain; print('env ok')"
