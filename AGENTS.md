# neroued_vectorizer 开发指南

先读 [README.md](README.md) 了解构建和公共接口，修改代码前阅读 `.cursor/rules/` 中适用的规则。

## 当前阶段

项目正在为算法重写整理结构。当前 C++ 核心仍包含 V1 和 V2，默认使用 V1；是否保留两种模式由后续设计决定。

重写目标是默认参数下获得良好结果。现有算法、配置参数和发布版本不构成新算法必须继承的设计约束。结构清理与算法行为变更分开进行。

## 模块导航

| 路径 | 职责 |
|---|---|
| `include/neroued/vectorizer/` | 公共 API、配置、结果、颜色与错误类型 |
| `src/vectorizer.cpp`、`src/pipeline.h` | 输入入口与管线公共接口 |
| `src/pipeline.cpp`、`src/pipeline_v2.cpp` | 当前 V1、V2 流程编排 |
| `src/preprocess/` | 缩放与平滑 |
| `src/segment/`、`src/quantize/` | 颜色分割、量化、区域处理 |
| `src/boundary/`、`src/contour/` | 边界图、轮廓装配与薄线处理 |
| `src/curve/` | 贝塞尔曲线、拟合与路径优化 |
| `src/stacking/` | 形状排序与遮挡区域扩展 |
| `src/trace/` | Potrace、拓扑处理与覆盖修补 |
| `src/output/` | 形状合并与 SVG 写出 |
| `src/detail/` | 内部图像、ICC 和形状类型工具 |
| `python/bindings.cpp` | pybind11 绑定 |
| `python/neroued_vectorizer/` | Python 包与 `_core.pyi` 类型桩 |
| `apps/raster_to_svg.cpp` | 矢量化 CLI |
| `tests/test_vectorizer.cpp`、`python/tests/test_vectorize.py` | 公共输入输出接口测试 |
| `ci/`、`.github/workflows/`、`pyproject.toml` | 依赖构建、CI、Python 打包与发布 |

## 实现约束

- C++20；公共命名空间为 `neroued::vectorizer`，内部实现为 `neroued::vectorizer::detail`。
- 公共头文件使用 `<neroued/vectorizer/xxx.h>`，内部头文件使用相对于 `src/` 的引用。
- 内部实现细节放在 `src/`，复用现有工具函数。
- 修改的 C++ 文件执行 `clang-format -i <files>`，遵循仓库 `.clang-format`。
- 公共接口、配置、依赖或构建变化，同步 README；Python 接口变化同步类型桩。
- 增删源文件时同步 CMake 和本文件的模块导航。
- 在独立分支工作；未获要求不创建提交或推送。

## 验证

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

python -m pip install .
python -m pytest python/tests -q
```

当前测试只验证公共输入输出，不代表图像质量或几何正确性已经通过验收。算法变更需要针对受影响的可见行为和几何性质选择检查，例如透明度、孔洞、薄线和边界关系。

默认效果使用统一默认配置检查；逐图调参的结果单独报告。质量、耗时、峰值内存和 SVG 复杂度分别记录，保留能解释结论的证据。测试输入与检查规模由实际需求决定。
