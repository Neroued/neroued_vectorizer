# neroued_vectorizer

将栅格图像转换为 SVG 的 C++20 库，提供 Python 绑定和命令行工具。

当前保留两条实现：V1 使用颜色分割、共享边界拟合及 Potrace；V2 使用颜色量化、形状排序和逐层 Potrace。两者均为后续算法重写前的现有实现。

![现有实现示例](docs/example.png)

## Python

```bash
pip install neroued-vectorizer
```

```python
import neroued_vectorizer as nv

result = nv.vectorize("input.png")
result.save("output.svg")

print(result.width, result.height)
print(result.num_shapes)
print([color.to_rgb255() for color in result.palette])
```

`vectorize` 接受文件路径字符串、编码后的图像 `bytes`，或 `uint8` NumPy 数组。数组使用 BGR、BGRA 或灰度格式，形状为 `(H, W, 3)`、`(H, W, 4)` 或 `(H, W)`。

```python
from pathlib import Path
import numpy as np

result = nv.vectorize(Path("input.png").read_bytes())
result = nv.vectorize(np.full((64, 96, 3), 128, dtype=np.uint8))

config = nv.VectorizerConfig()
config.pipeline_mode = nv.PipelineMode.V2  # 默认 V1
config.num_colors = 8                     # 默认 0，自动选择
result = nv.vectorize("input.png", config)
```

结果提供 `svg_content`、`width`、`height`、`num_shapes`、`resolved_num_colors`、`palette` 和 `save(path)`。`Rgb` 使用线性 sRGB 分量，通过 `from_rgb255` / `to_rgb255` 与 8 位 sRGB 转换。

现有配置的完整定义见 [config.h](include/neroued/vectorizer/config.h)，Python 接口见 [类型桩](python/neroued_vectorizer/_core.pyi)。`smoothness`、SLIC、亚像素和薄线参数主要用于 V1；V2 使用不同的路径优化策略，部分参数含义不同。

当前透明度处理只区分 alpha 为零和非零，不保留半透明。完全透明输入在 V2 中会报错；透明像素的隐藏 RGB 仍可能影响分色。V1 的共享边界阶段也不代表最终输出具有严格的无重叠保证。

## 依赖与构建

| 依赖 | 用途 |
|---|---|
| OpenCV ≥ 4.5 | 图像解码和处理，使用 core、imgproc、imgcodecs |
| Potrace | 位图轮廓追踪 |
| spdlog、Clipper2 | 日志与几何运算；支持仓库子模块、已安装库或 CMake 自动获取 |
| lcms2、libjpeg | 可选的 JPEG ICC 色彩管理 |
| OpenMP | 可选的并行计算 |
| pybind11、scikit-build-core、setuptools-scm | Python 构建时使用 |
| GoogleTest | C++ 测试构建时自动获取 |

Ubuntu / Debian：

```bash
sudo apt install libopencv-dev libpotrace-dev liblcms2-dev libjpeg-dev
```

macOS：

```bash
brew install opencv potrace little-cms2 jpeg
```

Windows 依赖构建见 [ci/install-deps-windows.bat](ci/install-deps-windows.bat)。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| CMake 选项 | 默认值 | 用途 |
|---|---|---|
| `NV_BUILD_APPS` | ON | 构建 `raster_to_svg` |
| `NV_BUILD_TESTS` | ON | 构建 C++ 接口测试 |
| `NV_BUILD_PYTHON` | OFF | 构建 Python 扩展，需要 pybind11 |

仅构建核心库：

```bash
cmake -S . -B build -DNV_BUILD_APPS=OFF -DNV_BUILD_TESTS=OFF
cmake --build build -j
```

`cmake --install build --prefix <prefix>` 安装头文件、静态库，以及已启用的 CLI / Python 扩展。

从源码构建并测试 Python 包：

```bash
python -m pip install .
python -m pip install pytest
python -m pytest python/tests -q
```

Python 测试使用内嵌小图，不需要额外图片集或 Python 图像解码库。当前测试覆盖接口和文件输出；图像质量、拓扑及性能需在算法重写时另行验证。

## 命令行

```bash
./build/apps/raster_to_svg --image input.png --out output.svg
./build/apps/raster_to_svg --image input.png --out output.svg --pipeline v2
```

省略 `--out` 时输出到输入文件同目录的 `.svg` 文件。常用参数为 `--colors`、`--pipeline` 和 `--log-level`；完整参数见 `--help`。

## C++ 集成

```cmake
add_subdirectory(path/to/neroued_vectorizer EXCLUDE_FROM_ALL)
target_link_libraries(your_target PRIVATE neroued::vectorizer)
```

```cpp
#include <neroued/vectorizer/vectorizer.h>

neroued::vectorizer::VectorizerConfig config;
config.num_colors = 8;
auto result = neroued::vectorizer::Vectorize("input.png", config);
```

`Vectorize` 另有编码图像缓冲区和 `cv::Mat` 重载，见 [vectorizer.h](include/neroued/vectorizer/vectorizer.h)。

## 仓库与发布

- `include/`、`src/`：公共 C++ 接口与核心实现。
- `python/`：Python 包、绑定、类型桩及接口测试。
- `apps/`：矢量化 CLI。
- `tests/`：C++ 公共输入输出测试。
- `ci/`、`.github/workflows/`：跨平台构建、测试与 wheel 发布。
- 模块定位及开发要求见 [AGENTS.md](AGENTS.md)。

版本号由 Git 标签派生。发布工作流将 `v*` 预发布标签上传到 TestPyPI，正式标签上传到 PyPI；源码包与 wheels 一起构建。当前 wheel 矩阵为 Python 3.10–3.14、Linux x86_64、macOS arm64 和 Windows x86_64。

本项目使用 [GPL-3.0-or-later](LICENSE) 许可证。
