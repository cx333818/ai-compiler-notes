# IR 读法、CFG / Basic Block 与 SSA 笔记

## 1. IR 基础与 4 槽位速读模板

**IR（Intermediate Representation，中间表示）** 是编译器介于源码与硬件机器码之间的中间数据结构，核心价值在于将 **M 种前端 × N 种后端** 解耦为 **M + N**，并复用同一套优化 Pass。

> 屏幕上打印的 `.ll` / `.mlir` / `.bril` 文本仅用于调试查看；编译器内存中操作的是结构体/对象构成的图。

### 通用 4 槽位指令公式

```text
result  :  int  =  id    v1
  ↑         ↑       ↑     ↑
 目标变量   类型   操作码  参数列表
 (dest)   (type) (op)   (args)
```

- 无返回值的指令（`br`、`jmp`、`store`、`print`）省去 `dest : type =`。
- MLIR / Triton 等高层 IR 末尾通常还带编译期属性槽 `attrs`（如 `alignment = 32`、布局、padding）。
- **一眼判 SSA**：扫描 `dest` 列，若同一变量名出现 ≥ 2 次，则**不是 SSA**。

### 跨层 IR 槽位排布（以 `v9 = v7 * v8` 为例）

| 层级 / IR | 写法 | 槽位排布 |
| :--- | :--- | :--- |
| Bril | `v9: int = mul v7 v8;` | `dest : type = op args` |
| LLVM IR | `%v9 = mul i32 %v7, %v8` | `dest = op type args` |
| MLIR / Triton TTIR | `%v9 = arith.muli %v7, %v8 : i32` | `dest = dialect.op args : type` |
| PTX / RISC-V | `mul.lo.s32 %r9, %r7, %r8;` / `mul a0, a1, a2` | 助记符含位宽/类型，落到物理寄存器 |

---

## 2. CFG 与 Basic Block

### 核心概念防混
- **AST 的 `BLOCK`**：源码里的 `{ ... }`（复合语句 + 作用域，内部可含 `if` / `for`）。
- **CFG 的 Basic Block**：单入口、单出口的**纯直线指令节点**——**进只能从头进（Label / 入口），出只能从尾出（Terminator）**。
- **CFG 整张图**：由 Basic Block（节点）+ 有向边（分支出边、循环回边）构成；与 IR 合体表达“节点内算什么、节点间怎么跳”。

### 跳转指令 vs 终结指令（Terminator）
- **跳转指令（Jump / Branch）**：无条件跳转（`jmp` / `cf.br` / `br label`）与条件分支（`br` / `cf.cond_br` / `switch`）。
- **终结指令（Terminator）**：位于 Basic Block 末尾、合法结束当前块的指令。满足 **`跳转指令 ⊂ 终结指令`**——除跳转/分支外，还包括 `ret` / `func.return`（出边 = 0）、`unreachable`、`scf.yield`。
- **易混反例**：普通 `call` **不是** Terminator（返回后仍继续执行当前块下一条指令）。
- **教学 vs 工业**：Bril 允许隐式 Fall-through；LLVM IR / MLIR 强制每个 Block 末尾**有且仅有 1 条 Terminator**。

### 建 CFG 铁律
1. 第一遍建图是**纯局部、机械式**的：非跳转/终结指令默认顺延（**Fall-through**）到物理下一条指令（Label 不占指令位置）；结构建图不做布尔常量求值。
2. 除 `ret` 或函数物理最后一条指令外，每条指令（及基本块）至少有 1 条出边。
3. **不可达死块**（入度 = 0 的悬空节点）留到第二遍从入口做 BFS/DFS 可达性遍历时，连同其 Fall-through 假边一并消除（避免后续多插无用 `φ` 或污染数据流分析）。

### 线性指令 → CFG 两步算法（补齐边界版）

```python
def form_blocks(instrs):
    """按 Label（切入口）OR Terminator（切出口）双条件切分基本块"""
    blocks = []
    label_to_idx = {}
    cur_block = []
    pending_label = None

    def flush():
        nonlocal cur_block, pending_label
        if cur_block:
            if pending_label is not None:
                label_to_idx[pending_label] = len(blocks)
            blocks.append(cur_block)
            cur_block = []
            pending_label = None

    for instr in instrs:
        if is_label(instr):
            flush()                      # 收口前一个无 Terminator 的块
            pending_label = instr.label
        else:
            cur_block.append(instr)
            if is_terminator(instr):     # jmp / br / ret
                flush()

    flush()  # 收尾：防止末尾无 Terminator 的块丢失
    return blocks, label_to_idx


def build_cfg(blocks, label_to_idx):
    """由 Basic Blocks 构建邻接表"""
    cfg = {idx: [] for idx in range(len(blocks))}
    for idx, block in enumerate(blocks):
        last = block[-1]
        if last.op == "jmp":
            cfg[idx].append(label_to_idx[last.dest])
        elif last.op == "br":
            cfg[idx].append(label_to_idx[last.true])
            cfg[idx].append(label_to_idx[last.false])
        elif last.op == "ret":
            pass  # 0 条出边
        elif idx + 1 < len(blocks):
            cfg[idx].append(idx + 1)  # Fall-through
    return cfg
```

### 典型 CFG 结构速览

```text
案例 A（直线）        案例 B（jmp + 死块）       案例 C（br 三角汇合）       案例 D（for + if-else）
  const 5            const 4 → jmp ──┐            entry (br)              [entry: acc=0, i=0]
     ↓                               ↓            ╱        ╲                       ↓
  print v            const 2 (死块)  │        [then]     [else]             [cond: i < n ?] ─(F)─▶ [exit: ret]
                      └─(假边)──────▶ print v    │       const 2                   ↓ (T)
                                                  ╲      ╱ (fall-through)    [body: i > 5 ?]
                                                 print v (汇合点)             ╱           ╲
                                                                          [then]        [else]
                                                                            ╲             ╱
                                                                        [latch: i++] ─(回边)─▶ cond
```

> **常见手绘陷阱**：`for + if-else` 中，`return` 的入边只能来自 `cond`（`i < n` 为假），不能从 `if`/`else` 直接连出；`for(i=0; i<n; i++)` 必须拆入 `entry`（初始化）、`cond`（判断）和 `latch`（步进）三个块。

---

## 3. SSA（静态单赋值）

### 定义与 SSA 哲学
- **定义**：IR 文本中每个变量名最多只能在 `=` 左边定义 1 次（“静态”指代码文本，非运行期只执行 1 次，也非 C 的 `static` 变量）。
- **核心收益**：唯一 Def-Use 链，大幅简化常量传播、CSE、DCE 与数据流分析。
- **三句本质**：
  - `definitions == variables`：变量与唯一定义语句等价。
  - `instructions == values`：指令本身即结果值对象（LLVM 中 `Instruction` 继承 `Value`）。
  - `arguments == data flow graph edges`：参数直接指向唯一定义指令（CFG 边管控制流，SSA 参数管数据流）。

### 三个高频问题速记
1. **源码需要手写 `a0/a1` 吗？**
   - 不需要。`-O1/-O2/-O3` 下编译器自动转 SSA（如 LLVM `mem2reg`）；`-O0` 下保留栈上 `alloca/load/store` 便于调试。
2. **名字变多会增加寄存器压力吗？**
   - 不会。虚拟值 ≠ 物理寄存器；决定压力的是**同一时刻活跃（Live）值的峰值**，而非名字总数（类比 CPU Register Renaming，消除了 WAR/WAW 假依赖）。
   - 边界：真正容易抬高 GPU 寄存器压力甚至引发 Spill（`LDL`/`STL`）的，往往是跑在 SSA 上的激进优化（如过度 LICM/CSE/流水预取）拉长了活跃区间。
3. **死变量的两种语境**：
   - **全程未被使用（DCE）**：无副作用（非 `store`/`print`/原子操作）时可直接删指令。
   - **某点之后不再使用（Liveness）**：该点起占用的物理寄存器或片上 **UB / SRAM** 可安全复用。

---

## 4. `φ`（Phi）节点、支配关系与 Out-of-SSA

### `φ` 节点语义
- 运行期单次只会从某一条前驱边进入汇合块；`φ` 表达**“看谁来了，谁来了就用谁的值”**（硬件类比：按来源边切换的 MUX）。
- **LLVM `phi` 的关键规则**（`%r = phi i32 [ %v0, %b0 ], [ %v1, %b1 ]`）：
  - 所有 `phi` 必须置顶在基本块最开头；每个前驱块严格对应一对 `[val, label]`；末尾 `fast-math-flags` 及 `!align`/`!range` 等元数据为可选优化提示。
  - **传入值的使用（Use）视为发生在“前驱块 → 当前块”的边上**——因此循环头第 1 行 `phi` 引用块尾才算出的 `%inc` 完全合法（Use 发生在回边上）。

### 支配关系、支配边界与支配树
- **支配（`A dom B`）**：从入口到达 `B` 的所有路径均必经 `A`（含 `A == B`）；若同时 `A ≠ B`，称为**严格支配（`A sdom B`）**。
- **支配边界（`DF(A)`）**：`Y ∈ DF(A)` ⇔ ① `A` 支配 `Y` 的至少一个前驱块；② `A` **不**严格支配 `Y`（允许 `Y == A`）。
  - 例：菱形图 `A → B/C → D` 中，`A` 严格支配 `D`，因此 **`D ∉ DF(A)`**，而 **`DF(B) = DF(C) = {D}`**。
  - 例：循环图 `entry → loop ↔ body → exit` 中，**`loop ∈ DF(body)`**（且 `loop ∈ DF(loop)`），而 **`exit ∉ DF(loop)`**。
- **支配树（Dominator Tree）**：每个节点以**直接支配者 `idom`**（最近的严格支配者）为父节点；菱形图 `A → B/C → D` 的支配树中，`B`/`C`/`D` 均直接挂在 `A` 下。
- **Cytron 两阶段构造 SSA**：
  1. 在变量定义块的**迭代支配边界（Iterated DF）**插入 `φ` 节点（工程上常配合 Liveness 做 Pruned SSA）；
  2. 沿**支配树 DFS** + 版本号栈统一重命名并填充各 `φ` 参数。

### Out-of-SSA（为何先造 `φ` 又拆 `φ`）
- **原因**：中端造 `φ` 是为了凑齐 SSA 让优化 Pass 极简高效；后端拆 `φ` 是因为真实芯片（RISC-V / GPU / NPU）只有可覆写物理寄存器，**无 `φ` 指令**。
- **做法**：在入边上（必要时切分关键边 **Critical Edge Splitting**）插入 `mov` 拷贝；通过寄存器合并（Coalescing）尽量把 `mov` 消成 0 条。
