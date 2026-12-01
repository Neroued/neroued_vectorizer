#!/bin/bash
set -euo pipefail

# ── CI dependency installer for macOS (arm64) ─────────────────────────────────
#
# Builds a minimal static OpenCV (core, imgproc, imgcodecs + PNG/WebP/TIFF bundled,
# Homebrew jpeg-turbo and system zlib shared with ICC loader) instead of `brew install opencv`
# to avoid pulling ffmpeg/vtk/openexr/tesseract into repaired wheels.

OPENCV_VER="4.14.0"
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"

brew install cmake ninja little-cms2 jpeg-turbo

BREW_PREFIX="$(brew --prefix)"
JPEG_PREFIX="$(brew --prefix jpeg-turbo)"

echo "Building static OpenCV ${OPENCV_VER} for macOS (${MACOSX_DEPLOYMENT_TARGET}) ..."
cd /tmp
curl -fsSL -o opencv.tar.gz \
    "https://github.com/opencv/opencv/archive/refs/tags/${OPENCV_VER}.tar.gz"
tar xzf opencv.tar.gz
cmake -S "opencv-${OPENCV_VER}" -B opencv-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET}" \
    -DCMAKE_PREFIX_PATH="${JPEG_PREFIX};${BREW_PREFIX}" \
    -DJPEG_ROOT="${JPEG_PREFIX}" \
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
    -DWITH_AVFOUNDATION=OFF \
    -DWITH_OPENCL=OFF \
    -DWITH_PROTOBUF=OFF \
    -DWITH_ADE=OFF \
    -DWITH_LAPACK=OFF \
    -DWITH_EIGEN=OFF
cmake --build opencv-build -j"$(sysctl -n hw.ncpu)"
sudo cmake --install opencv-build
rm -rf /tmp/opencv*

echo "=== macOS static dependency installation complete ==="
