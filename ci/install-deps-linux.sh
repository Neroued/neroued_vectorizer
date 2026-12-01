#!/bin/bash
set -euo pipefail

# ── CI dependency installer for manylinux_2_28 (AlmaLinux 8, x86_64 & aarch64) ──
#
# Builds a minimal static OpenCV (core, imgproc, imgcodecs + PNG/WebP/TIFF bundled,
# system libjpeg-turbo and zlib shared with ICC loader) with hidden symbol visibility
# so the resulting Python wheel has zero OpenCV shared-library symbol conflicts.

OPENCV_VER="4.14.0"

yum install -y epel-release || true
yum config-manager --set-enabled powertools 2>/dev/null \
    || dnf config-manager --set-enabled powertools 2>/dev/null \
    || true

yum install -y cmake gcc gcc-c++ make git curl lcms2-devel libjpeg-turbo-devel zlib-devel

install_opencv_static() {
    echo "Building static OpenCV ${OPENCV_VER} (core, imgproc, imgcodecs) ..."
    cd /tmp
    curl -fsSL -o opencv.tar.gz \
        "https://github.com/opencv/opencv/archive/refs/tags/${OPENCV_VER}.tar.gz"
    tar xzf opencv.tar.gz
    cmake -S "opencv-${OPENCV_VER}" -B opencv-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_CXX_VISIBILITY_PRESET=hidden \
        -DCMAKE_C_VISIBILITY_PRESET=hidden \
        -DCMAKE_VISIBILITY_INLINES_HIDDEN=ON \
        -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_LIST=core,imgproc,imgcodecs \
        -DBUILD_TESTS=OFF \
        -DBUILD_PERF_TESTS=OFF \
        -DBUILD_EXAMPLES=OFF \
        -DBUILD_opencv_apps=OFF \
        -DBUILD_ZLIB=OFF \
        -DBUILD_JPEG=OFF \
        -DBUILD_PNG=ON \
        -DBUILD_WEBP=ON \
        -DBUILD_TIFF=ON \
        -DWITH_JPEG=ON \
        -DWITH_PNG=ON \
        -DWITH_WEBP=ON \
        -DWITH_TIFF=ON \
        -DWITH_OPENEXR=OFF \
        -DWITH_JASPER=OFF \
        -DWITH_OPENJPEG=OFF \
        -DWITH_IPP=OFF \
        -DWITH_ITT=OFF \
        -DWITH_KLEIDICV=OFF \
        -DWITH_TBB=OFF \
        -DWITH_OPENMP=OFF \
        -DWITH_FFMPEG=OFF \
        -DWITH_GTK=OFF \
        -DWITH_V4L=OFF \
        -DWITH_OPENCL=OFF \
        -DWITH_PROTOBUF=OFF \
        -DWITH_ADE=OFF \
        -DWITH_LAPACK=OFF \
        -DWITH_EIGEN=OFF
    cmake --build opencv-build -j"$(nproc)"
    cmake --install opencv-build
    rm -rf /tmp/opencv*
}

install_opencv_static

echo "=== Linux static dependency installation complete ==="
