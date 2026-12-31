# ai-compiler-notes

个人整理的 AI 编译器基础原理、多层 IR 对照与最小验证实验笔记。

## 内容索引

| 路径 | 说明 |
| :--- | :--- |
| [ir-foundations/cfg-ssa.md](ir-foundations/cfg-ssa.md) | 扁平 IR 读法、CFG / Basic Block 构建算法、SSA / `φ`、支配关系与 Out-of-SSA |
| [ir-foundations/p5.md](ir-foundations/p5.md) | 数据流分析（p5：Reaching Definitions / Worklist / 单调性 / 四类分析总表 / Liveness 与 UB 复用） |
| [ir-foundations/p7.md](ir-foundations/p7.md) | 支配关系笔记（p7：Dom / idom / DF / `φ` 反推 / 后支配 / 自然循环与可规约 CFG / LICM） |
| [ir-foundations/loop-regalloc.md](ir-foundations/loop-regalloc.md) | 循环变换 4 件套、依赖合法性、3 道判题复盘、6 项算子-Pass 对照表与寄存器分配/GPU Spill |
| [ir-foundations/mlc-tensorir-relax.md](ir-foundations/mlc-tensorir-relax.md) | MLC 四大抽象、TensorIR（`MatMul+ReLU` Tiling/融合/缓冲压缩 67.93× 实测）、Relax 图融合与 HBM 定量算账 |
| [ir-foundations/llvm-vs-mlir.md](ir-foundations/llvm-vs-mlir.md) | Bril / LLVM IR / MLIR（`scf` / `cf` / `llvm`）对照、Block Arguments 与方言速查 |
| [experiments/demo-cfg-ssa/](experiments/demo-cfg-ssa/) | `for + if-else` 最小验证用例及 `clang 20.1.0 -O1` LLVM IR 输出摘录 |
| [experiments/mlc-tensorir-relax/](experiments/mlc-tensorir-relax/) | `apache-tvm 0.27` 一键复现脚本：`mm_relu_schedule.py`（TensorIR 调度与 Tile 消融）+ `relax_fuse_demo.py`（Relax 四步融合） |
| [experiments/mlir-env-check/](experiments/mlir-env-check/) | WSL2 LLVM/MLIR 19 一键复现指南、Out-of-tree CMake 模板、`basic_passes.mlir` 变换与 `FileCheck` 正反例回归测试 |

## 复现方式

在本地或 [Compiler Explorer](https://godbolt.org/) 中使用 `clang` 生成优化前后的 LLVM IR 对照：

```bash
clang -O0 -S -emit-llvm experiments/demo-cfg-ssa/demo.c -o -
clang -O1 -S -emit-llvm experiments/demo-cfg-ssa/demo.c -o -
```

在 WSL2 Ubuntu 22.04 中一键验收 MLIR 19 工具链与 `FileCheck` 回归测试：

```bash
bash experiments/mlir-env-check/verify.sh
```
