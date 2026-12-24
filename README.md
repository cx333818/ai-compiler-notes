# ai-compiler-notes

个人整理的 AI 编译器基础原理、多层 IR 对照与最小验证实验笔记。

## 内容索引

| 路径 | 说明 |
| :--- | :--- |
| [ir-foundations/cfg-ssa.md](ir-foundations/cfg-ssa.md) | 扁平 IR 读法、CFG / Basic Block 构建算法、SSA / `φ`、支配关系与 Out-of-SSA |
| [ir-foundations/llvm-vs-mlir.md](ir-foundations/llvm-vs-mlir.md) | Bril / LLVM IR / MLIR（`scf` / `cf` / `llvm`）对照、Block Arguments 与方言速查 |
| [experiments/demo-cfg-ssa/](experiments/demo-cfg-ssa/) | `for + if-else` 最小验证用例及 `clang 20.1.0 -O1` LLVM IR 输出摘录 |

## 复现方式

在本地或 [Compiler Explorer](https://godbolt.org/) 中使用 `clang` 生成优化前后的 LLVM IR 对照：

```bash
clang -O0 -S -emit-llvm experiments/demo-cfg-ssa/demo.c -o -
clang -O1 -S -emit-llvm experiments/demo-cfg-ssa/demo.c -o -
```
