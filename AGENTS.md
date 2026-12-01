# neroued_vectorizer 开发指南

先读 [README.md](README.md) 了解构建和公共接口，修改代码前阅读 `.cursor/rules/` 中适用的规则。

## 当前阶段

已完成 V4 矢量化引擎与干净 C++20 / Python API 重构：支持**水密法（Abutting）**与**覆盖叠层法（Overlapping）**两种拓扑组合模式、连续多类亚像素反混合、线性/椭圆径向渐变预提取、半边平面拓扑与 T 型交点物理遮挡分析、全局 DP 最优三次贝塞尔拟合、解析抗锯齿面积精修、几何图元识别与中心线提取。旧管线、Potrace 与 Clipper2 依赖已移除，许可证为 Apache-2.0。

质量检查分别评估原尺寸色差（`mean/p95/p99/edge ΔE`）、半尺寸一致性、4× 放大真实几何位移、锚点复杂度、接缝/透明度误差与运行耗时，不以单一分数代替全面验收。

## 模块导航

| 路径 | 职责 |
|---|---|
| `include/neroued/vectorizer/` | 零第三方依赖 C++20 公共头：`vectorizer.h`（`ImageView` / `PixelFormat` / `Vectorize`）、`config.h`、`result.h`（8-bit sRGB `Rgb`、`svg`、`elapsed_ms`、`QualityMetrics`）、`logging.h`、`error.h` 及可选 OpenCV 桥接 `opencv.h` |
| `src/config.cpp`、`src/logging.cpp`、`src/vectorizer.cpp`、`src/pipeline.cpp` | 12 种预设映射、私有命名日志、输入分发与多轨管线调度 |
| `src/detail/types.h`、`color_space.h`、`log.h`、`thread_pool.h`、`svg_number.h` | 统一内部几何/拓扑/场景模型、OKLab/sRGB LUT、内部日志入口、常驻 C++20 线程池（支持 `max_threads`） |
| `src/detail/icc_utils.*` | JPEG/PNG ICC、EXIF 方向、16 位加载与原生零依赖 GIF 解码 |
| `src/preprocess/` | `deblock.cpp`（JPEG 8×8 去块）、`denoise_filter.cpp`（多尺度 À-Trous 保边滤波/JPEG 色度去振铃/纯色掩码/纸面光照归一）、`normalize.cpp`（规范化、像素画检测与 6 类图像分类器） |
| `src/paint/` | `gradient_detect.cpp`（并行线性/椭圆径向渐变预提取）、`quantize.cpp`（色度加权 OKLab-Otsu/Lloyd/稀有色/B&W）、`edge_settle.cpp`（混色归位、Potts-MRF 空间正则化与对比度加权去噪）、`face_refine.cpp`（后拓扑 Per-Face 局部色彩与偏心径向/线性渐变升级）、`soft_unmix.cpp`（Track A 稀疏并行亚像素反混合） |
| `src/topology/` | `planar_builder.cpp`（精确半边 DCEL 与包含树）、`subpixel_crack.cpp`（对称亚像素边缘定位、硬抠图平滑与 `float` B 样条等值面）、`junctions.cpp`（T 型交点物理遮挡投票与 2D 楔形精修） |
| `src/geometry/` | `dp_bezier.cpp`（全局 DP 最优三次贝塞尔、自适应 `SmoothContour`、模糊角恢复与局部非交叉恢复）、`primitives.cpp`（几何图元识别与生成）、`analytic_polish.cpp`（AABB 剪枝 2×2 耦合张量解析面积精修）、`centerline.cpp`（Meijster EDT + Guo-Hall 中心线提取） |
| `src/compose/` | `compose_util.h`、`abutting.cpp`（水密法 + 合并剪裁接缝描边 + 同色合并）、`overlapping.cpp`（覆盖叠层法 + 安全去孔 + T 交点干线延拓 + 限幅法向微扩）、`alpha_compose.cpp`（16 位独立渐变/复杂透明蒙版） |
| `src/output/write_svg.cpp`、`src/eval/quality.cpp` | 紧凑标准 SVG 写出（`H/V/S`、自适应精度、原生图元、嵌套 `<g>`、偏心径向/线性渐变与 `<mask>`）、可选 LunaSVG 诊断（受 `NV_ENABLE_QUALITY_EVAL` 控制） |
| `python/`、`apps/`、`web/` | pybind11 Python 绑定（零 OpenCV 头依赖）与易用包装/类型桩、CLI 工具 `raster_to_svg`、FastAPI + Pillow 可视化调试面板 |
| `tests/`、`python/tests/` | API/格式/透明度/拓扑/模式回归测试与多格式 wheel 冒烟测试 |
| `ci/`、`.github/workflows/`、`pyproject.toml` | 静态 OpenCV 跨平台构建、四平台 wheel（Linux x86_64/aarch64、macOS arm64、Windows AMD64）与 PyPI / GitHub Release 发布 |

## 实现约束

- C++20；公共命名空间为 `neroued::vectorizer`，内部实现为 `neroued::vectorizer::detail`。
- 公共头文件使用 `<neroued/vectorizer/xxx.h>` 且严禁引入第三方库头（OpenCV/spdlog 等）；内部头文件使用相对于 `src/` 的引用。
- 严格遵守跨平台 C++20（不使用 `M_PI`、`constexpr std::pow`、VLA、GCC 扩展或 OpenMP 3+）。
- 修改的 C++ 文件执行 `clang-format-18 -i <files>`，遵循仓库 `.clang-format`。
- 公共接口、配置、依赖或构建变化，同步 README；Python 接口变化同步类型桩。
- 增删源文件时同步 CMake 和本文件的模块导航。
- 在独立分支工作；未获要求不创建提交或推送。

## 验证

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNV_BUILD_TESTS=ON -DNV_BUILD_APPS=ON -DNV_BUILD_PYTHON=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure

python -m pip install . --config-settings=build-dir=build
python -m pytest python/tests -q
```
