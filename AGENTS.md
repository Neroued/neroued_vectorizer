# neroued_vectorizer 开发指南

先读 [README.md](README.md) 了解构建和公共接口，修改代码前阅读 `.cursor/rules/` 中适用的规则。

## 当前阶段

已完成 V3 矢量化引擎重写：支持**水密法（Abutting）**与**覆盖叠层法（Overlapping）**两种拓扑组合模式、连续多类亚像素反混合、线性/椭圆径向渐变预提取、半边平面拓扑与 T 型交点物理遮挡分析、全局 DP 最优三次贝塞尔拟合、解析抗锯齿面积精修、几何图元识别与中心线提取。旧管线、Potrace 与 Clipper2 依赖已移除。

质量检查分别评估原尺寸色差（`mean/p95/p99/edge ΔE`）、半尺寸一致性、4× 放大真实几何位移、锚点复杂度、接缝/透明度误差与运行耗时，不以单一分数代替全面验收。

## 模块导航

| 路径 | 职责 |
|---|---|
| `include/neroued/vectorizer/` | 公共入口、V3 模式/拓扑/预设配置、结果与可选质量诊断 |
| `src/config.cpp`、`src/vectorizer.cpp`、`src/pipeline.cpp` | 12 种预设映射、输入分发、多轨管线调度 |
| `src/detail/types.h`、`color_space.h`、`thread_pool.h`、`svg_number.h` | 统一内部几何/拓扑/场景模型、OKLab/sRGB LUT、C++20 线程池 |
| `src/detail/icc_utils.*` | JPEG/PNG ICC、EXIF 方向与 16 位加载 |
| `src/preprocess/` | `deblock.cpp`（JPEG 8×8 去块）、`denoise_filter.cpp`（双边滤波/纯色掩码/纸面光照归一）、`normalize.cpp`（规范化与连续色调分类） |
| `src/paint/` | `gradient_detect.cpp`（线性/椭圆径向渐变预提取）、`quantize.cpp`（OKLab-Otsu/Lloyd/稀有色/B&W）、`edge_settle.cpp`（混色归位与去噪）、`soft_unmix.cpp`（Track A 连续亚像素反混合） |
| `src/topology/` | `planar_builder.cpp`（精确半边 DCEL 与包含树）、`subpixel_crack.cpp`（对称亚像素边缘定位与 B 样条等值面）、`junctions.cpp`（T 型交点物理遮挡投票与 2D 楔形精修） |
| `src/geometry/` | `dp_bezier.cpp`（全局 DP 最优三次贝塞尔、模糊角恢复与局部非交叉恢复）、`primitives.cpp`（几何图元识别与生成）、`analytic_polish.cpp`（解析像素面积覆盖率 LM 精修）、`centerline.cpp`（Meijster EDT + Guo-Hall 中心线提取） |
| `src/compose/` | `compose_util.h`、`abutting.cpp`（水密法 + 剪裁接缝描边 + 同色合并）、`overlapping.cpp`（覆盖叠层法 + 安全去孔 + T 交点排序 + 限幅法向微扩）、`alpha_compose.cpp`（独立渐变/复杂透明蒙版） |
| `src/output/write_svg.cpp`、`src/eval/quality.cpp` | 标准 SVG 写出（原生图元、嵌套 `<g>`、渐变与 `<mask>`）、可选 LunaSVG 诊断 |
| `python/`、`apps/`、`web/` | pybind11 Python 绑定与类型桩、CLI 工具 `raster_to_svg`、FastAPI 可视化调试面板 |
| `tests/`、`python/tests/` | 几何、颜色、透明度、水密/叠层、图元、中心线、ICC/EXIF 与基准测试 |
| `ci/`、`.github/workflows/`、`pyproject.toml` | 构建、跨平台检查与 wheel 发布 |

## 实现约束

- C++20；公共命名空间为 `neroued::vectorizer`，内部实现为 `neroued::vectorizer::detail`。
- 公共头文件使用 `<neroued/vectorizer/xxx.h>`，内部头文件使用相对于 `src/` 的引用。
- 严格遵守跨平台 C++20（不使用 `M_PI`、`constexpr std::pow`、VLA、GCC 扩展或 OpenMP 3+）。
- 修改的 C++ 文件执行 `clang-format -i <files>`，遵循仓库 `.clang-format`。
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
