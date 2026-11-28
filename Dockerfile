FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Install GCC 13 (default on Ubuntu 24.04), Make, Git, Valgrind, wget, and debug/sanitizer libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc-13 \
    g++-13 \
    make \
    git \
    wget \
    curl \
    valgrind \
    gdb \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Ensure gcc/g++ explicitly resolve to version 13
RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-13 100

# Install CMake 4.2.3 (matches module load cmake/4.2 on Lichtenberg)
RUN wget -q https://github.com/Kitware/CMake/releases/download/v4.2.3/cmake-4.2.3-linux-x86_64.sh -O /tmp/cmake.sh \
    && chmod +x /tmp/cmake.sh \
    && /tmp/cmake.sh --skip-license --prefix=/usr/local \
    && rm /tmp/cmake.sh

# Add a no-op `module` function so Lichtenberg scripts don't fail if run locally
RUN echo 'module() { echo "[Docker] Ignoring cluster command: module $*"; }' >> /etc/bash.bashrc

WORKDIR /workspace
CMD ["/bin/bash"]