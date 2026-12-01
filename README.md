# neroued_vectorizer

将栅格图像转换为高质量自包含 SVG 的 C++20 矢量化引擎（V3），提供 Python 绑定与命令行工具。

核心管线对标并拓展了 Adobe Illustrator 的两种矢量化拓扑模式——**水密法（Abutting）**与**覆盖叠层法（Overlapping）**——结合连续多类亚像素反混合、渐变预提取、全局动态规划最优三次贝塞尔拟合、解析抗锯齿面积梯度微调与骨架中心线提取，兼顾原尺寸保真、放大几何美感与可编辑性。

## 主要特性

- **双拓扑矢量化模式**：
  - `TraceMethod::Abutting`（水密法）：所有相邻区域共享严格一致的半边拓扑与规范三次贝塞尔曲线，支持 `None`、`ClippedSeamStrokes`（剪裁接缝描边防背景透出）与 `MicroOverlap` 三种接缝策略，并自动合并同色非嵌套区域。
  - `TraceMethod::Overlapping`（覆盖叠层法）：基于精确包含树自动填实被不透明子区域完全覆盖的孔洞（透明/半透明孔洞保持原样），结合 T 型交点物理遮挡投票与 OKLab 亮度序确定叠放层级，并对非嵌套相邻区域执行限幅解析法向微扩以杜绝缝隙。
- **自适应多轨管线与 6 类通用图像分类器**：
  - **Track A（扁平图形连续亚像素反混合）**：自动选择线性光或 sRGB 混合空间，采用紧凑稀疏 16B/px 混合场、行带并行单纯形最小二乘、跨边消歧与 `float` 三次 B 样条隐式等值面恢复 `< 0.15 px` 亚像素轮廓。
  - **Track B/C（插画与照片感知管线）**：自动识别扁平 Logo、渐变混合、动漫/数码插画、自然照片、黑白扫描与整数倍放大像素画；结合带边障多尺度 À-Trous 保边滤波、OKLab 亮度引导 JPEG 色度去振铃、4 色 Gauss-Seidel Potts-MRF 空间标签平滑、对比度加权去噪与后拓扑 **Per-Face 局部色彩与线性/偏心径向渐变精修**。
  - **零调参默认体验**：`TraceMethod::Auto` 自动为扁平图形/插画/照片选择覆盖叠层法（显式指定 `Abutting` 时严格保持水密法并合并同色接缝描边）；`max_working_dim = 0` 自动限制超大高分图的工作长边（插画/照片 1280px，Logo/黑白 2048px）并将全部矢量几何等比回放至原始 `viewBox`。
- **解析几何与中心线**：
  - **全局 DP 最优三次贝塞尔拟合**：以最少锚点与曲率公平能量求解全局最优 G1 曲线，内置分辨率自适应 `SmoothContour`、模糊圆角恢复、硬抠图阶梯平滑、直线/圆弧/水平垂直吸附、几何图元识别（`<circle>`、`<ellipse>`、`<rect>`、圆角矩形、正多边形）与局部自交/交叉恢复。
  - **可微解析抗锯齿精修**：基于解析像素面积覆盖率、段级 AABB 剪枝与 2×2 耦合张量 Gauss-Newton 对高对比度共享曲线执行阻尼精修，不依赖主循环回渲。
  - **紧凑标准 SVG 与中心线**：输出 `H`/`V`/`S` 紧凑路径指令与按画布自适应坐标精度；Meijster 精确欧氏距离变换 + Guo-Hall 细化中心线提取。
- **完整格式、色彩与透明支持**：原生零依赖解码 GIF87a/89a（含透明色与隔行），处理 JPEG/PNG ICC 色彩配置与 EXIF 方向，保留 16 位输入；自动区分不透明、抗锯齿抠图边缘、单区域半透明与 16 位独立渐变/复杂透明蒙版。

## Python

```python
import neroued_vectorizer as nv

# 默认自动模式
result = nv.vectorize("input.png")
result.save("output.svg")

# 使用内置预设（支持 12 种预设）
cfg = nv.VectorizerConfig.from_preset(nv.TracePreset.FlatLogo)
cfg.method = nv.TraceMethod.Overlapping
cfg.compute_quality = True
result = nv.vectorize("logo.png", cfg)

print(result.width, result.height, result.num_shapes, result.num_anchors)
print(result.quality.mean_delta_e, result.quality.p95_delta_e)
```

输入支持文件路径 `str`、编码图像 `bytes`，以及 `uint8` / `uint16` 的灰度、BGR、BGRA NumPy 数组（支持非连续切片）。`alpha == 0` 处的隐藏 RGB 不影响结果。

### 内置预设

`Auto`、`FlatLogo`、`Illustration`、`HighFidelityPhoto`、`LowFidelityPhoto`、`Colors3`、`Colors6`、`Colors16`、`ShadesOfGray`、`BlackAndWhiteLogo`、`TechnicalDrawing`、`LineArt`（也可通过 `VectorizerConfig.from_preset_name("flat_logo")` 按名称构造）。

### 关键配置

| 配置 | 默认值 | 含义 |
|---|---:|---|
| `mode` | `Auto` | `Auto` / `FlatGraphic` / `Illustration` / `Photo` / `Grayscale` / `BlackAndWhite` / `LineArt` |
| `method` | `Auto` | `Auto`（自动选叠层/黑白选水密）、`Abutting`（水密法）或 `Overlapping`（覆盖叠层法） |
| `seam_strategy` | `ClippedSeamStrokes` | 水密法接缝策略：`None` / `ClippedSeamStrokes` / `MicroOverlap` |
| `palette` | `Auto` | `Auto` / `Limited` / `FullTone` |
| `max_colors` | `16` | `Limited` / `Grayscale` 目标色数 `[2, 256]` |
| `color_detail` | `85.0` | `Auto` / `FullTone` 色彩细节 `[0, 100]` |
| `path_fidelity` | `60.0` | 曲线拟合紧密度 `[0, 100]` |
| `corners` | `65.0` | 锐角敏感度 `[0, 100]` |
| `noise_min_area` | `8` | 最小保留连通域面积（px²，`0` 保留单像素特征） |
| `detect_gradients` | `true` | 线性与椭圆径向渐变自动检测 |
| `detect_shapes` | `false` | 闭合轮廓几何图元识别（圆/椭圆/矩形/圆角矩形/正多边形） |
| `snap_curves_to_lines` | `false` | 直线、圆弧与水平/垂直方向吸附 |
| `create_fills` / `create_strokes` | `true` / `false` | 填充区域与中心线描边输出开关 |
| `ignore_background` | `false` | 忽略贴边背景区域 |
| `auto_grouping` | `true` | 按视觉包含层级输出嵌套 `<g>` 分组 |
| `analytic_polish` | `true` | 解析抗锯齿覆盖率曲线精修（2×2 耦合张量 Gauss-Newton） |
| `refine_face_colors` | `true` | 后拓扑逐面局部色彩重算与平滑面渐变自动升级 |
| `max_working_dim` | `0` | 工作长边上限：`0` 自动（照片/插画 1280，Logo 2048），`> 0` 手动上限，`< 0` 不缩放 |
| `max_threads` | `0` | 常驻线程池每调用并发上限（`0` 表示自动硬件并发） |
| `compute_quality` | `false` | 启用后用 LunaSVG 回渲填充 `result.quality`（不参与主流程优化） |

## Web 可视化调试面板

仓库内置基于 FastAPI 的交互式 Web Studio（[web/app.py](web/app.py)），支持本地图片上传/拖拽/剪贴板粘贴、内置测试示例、全部参数与 12 种预设实时调节、水密法/覆盖叠层法一键切换、**左右同步对比**与**卷帘拖动对比**、滚轮锚点缩放（10%–3200%）与拖拽平移、轮廓线框检视、实时 $\Delta E$ 质量指标、调色板吸色与 SVG 导出：

```bash
python3 web/app.py
# 默认监听 http://127.0.0.1:8765，可指定 --host 0.0.0.0 --port 8080
```

依赖：`fastapi`、`uvicorn`（以及已安装的 `neroued_vectorizer`、`opencv-python`、`numpy`）。

## 命令行

```bash
./build/apps/raster_to_svg --image input.png --out output.svg
./build/apps/raster_to_svg --image logo.png --preset flat_logo --quality
./build/apps/raster_to_svg --image poster.png --method overlapping --colors 16 --shapes
./build/apps/raster_to_svg --image sketch.png --preset line_art --max-stroke-width 8
```

完整选项见 `./build/apps/raster_to_svg --help`。

## C++

```cmake
add_subdirectory(path/to/neroued_vectorizer)
target_link_libraries(your_target PRIVATE neroued::vectorizer)
```

```cpp
#include <neroued/vectorizer/vectorizer.h>

auto cfg = neroued::vectorizer::VectorizerConfig::FromPreset(
    neroued::vectorizer::TracePreset::FlatLogo);
auto result = neroued::vectorizer::Vectorize("logo.png", cfg);
```

公共头文件见 [include/neroued/vectorizer/](include/neroued/vectorizer/)，Python 类型声明见 [_core.pyi](python/neroued_vectorizer/_core.pyi)。

## 构建与测试

| 依赖 | 用途 |
|---|---|
| OpenCV ≥ 4.5 | 图像解码、基础矩阵运算与小规模线性求解 |
| zlib | PNG ICC 解压 |
| lcms2 + libjpeg（可选） | JPEG/PNG ICC 转换、CMYK JPEG |
| spdlog | 日志 |
| LunaSVG 3.5.0 | 可选质量评估（`compute_quality=true`）与测试回渲，CMake 自动获取 |
| pybind11 / scikit-build-core | Python 绑定构建 |
| GoogleTest | C++ 单元测试与基准，CMake 自动获取 |

核心引擎不再依赖 Potrace 或 Clipper2，跨平台多线程直接使用标准 C++20 `std::thread`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNV_BUILD_TESTS=ON -DNV_BUILD_APPS=ON -DNV_BUILD_PYTHON=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure

python -m pip install . --config-settings=build-dir=build
python -m pytest python/tests -q
```

许可证：[GPL-3.0-or-later](LICENSE)。
