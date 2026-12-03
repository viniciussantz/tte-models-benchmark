FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    gdal-bin \
    git \
    libboost-dev \
    libboost-serialization-dev \
    libbz2-dev \
    libexpat1-dev \
    libgdal-dev \
    libssl-dev \
    python3-dev \
    swig \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/cyang-kth/fmm.git /opt/fmm \
    && sed -i 's/^add_subdirectory(python)/# add_subdirectory(python)/' /opt/fmm/CMakeLists.txt \
    && mkdir -p /opt/fmm/build \
    && cd /opt/fmm/build \
    && cmake -DFMM_INSTALL_HEADER=OFF .. \
    && make -j"$(nproc)" \
    && make install \
    && ldconfig \
    && rm -rf /opt/fmm

WORKDIR /work
