# LLVM IR 与 MLIR 方言对照速查

> **概念纠偏**：**LLVM IR 本身没有“方言（Dialect）”**——它是一套固定、单层、贴近标量机器的 SSA 指令集。**方言是 MLIR 的机制**，允许在同一套基础设施里并存不同抽象层级的算子集合（如 `scf`、`cf`、`arith`、`func`、`llvm`，以及各 AI 芯片/框架方言），通过渐进式降级（Progressive Lowering）最终对接 LLVM 或专有硬件后端。

---

## 1. 菱形 `φ` 示例横向对照

| 维度 | Bril | LLVM IR | MLIR `scf` | MLIR `cf` | MLIR `llvm` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 抽象层级 | 教学扁平 IR | 单层固定 SSA | 结构化控制流（保留 `{ }`） | 扁平 CFG | 对接 LLVM IR 的桥 |
| 汇合值表示 | `phi` 指令 | `phi` 指令 | `scf.if` 返回值 + `scf.yield` | Block Argument | Block Argument |
| 块标签前缀 | `.lbl:` | `lbl:`（引用 `%lbl`） | 无（嵌套 Region） | `^lbl:` | `^lbl:` |
| 类型位置 | `dest : type = op` | `dest = op type` | 末尾 `: type` | 末尾 `: type` | 末尾 `: type` |
| 隐式 Fall-through | 允许 | 禁止（强制 Terminator） | Region 结尾 `yield` | 禁止（强制 Terminator） | 禁止（强制 Terminator） |

```mlir
// MLIR cf：Block Argument 替代 phi（Push 模式）
func.func @diamond(%a0: i32, %cond: i1) {
  cf.cond_br %cond, ^left, ^right
^left:
  %a1 = arith.addi %a0, %a0 : i32
  cf.br ^exit(%a1 : i32)
^right:
  %a2 = arith.muli %a0, %a0 : i32
  cf.br ^exit(%a2 : i32)
^exit(%a3: i32):
  func.call @print(%a3) : (i32) -> ()
  func.return
}
```

> `llvm` 方言仍保留 Block Arguments；仅在 `mlir-translate --mlir-to-llvmir` 时才翻回 LLVM `phi`。

---

## 2. MLIR Block Arguments vs LLVM `phi`

两者表达能力等价，但 MLIR 选择 Block Arguments 的 5 个工程原因：
1. **去掉 `phi` 必须置顶的限制**：变换 Pass 无需反复跳过块头特殊指令。
2. **统一函数参数**：函数入口块的参数就是函数参数，无需单独的 `Argument` 节点。
3. **规避“原子执行”与 Lost-Copy 陷阱**：LLVM 同一块头连续多条 `phi` 语义上同时读取旧值更新；若 Out-of-SSA 顺序插成 `a = b; b = a;` 会覆盖丢失旧值（Lost Copy）。Block Arguments 消除了这类直觉困惑。
4. **避免大前驱块编译耗时**：LLVM `phi` 传入列表无序，遇到成千上万前驱的块（如 `unwind`）需线性扫描；Block Arguments 消除了该瓶颈。
5. **支持单边独有值**：如 Swift SIL `switch_enum`（LLVM 需借助 `landingpad` 打补丁；MLIR 本身未利用此特性）。

---

## 3. 实战例程：`demo(int n)` 四方对照

对应实验文件：[experiments/demo-cfg-ssa/demo.c](../experiments/demo-cfg-ssa/demo.c) 与真实编译器输出 [demo_O1.ll](../experiments/demo-cfg-ssa/demo_O1.ll)。

### C 源码（`n = 7` 返回 `12`）
```c
int demo(int n) {
  int acc = 0;
  for (int i = 0; i < n; i++) {
    if (i > 5) acc = acc + i;
    else       acc = acc + 1;
  }
  return acc;
}
```

### Bril（非 SSA）
```bril
@demo(n: int): int {
  c0: int = const 0; c1: int = const 1; c5: int = const 5;
  i: int = id c0; acc: int = id c0;
.cond:
  loop_cmp: bool = lt i n;
  br loop_cmp .body .exit;
.body:
  if_cmp: bool = gt i c5;
  br if_cmp .then .else;
.then:
  acc: int = add acc i; jmp .latch;
.else:
  acc: int = add acc c1; jmp .latch;
.latch:
  i: int = add i c1; jmp .cond;
.exit:
  ret acc;
}
```

### MLIR `scf`（保留 `for` / `if` 嵌套框架）
```mlir
func.func @demo(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c5 = arith.constant 5 : i32
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
    %cond = arith.cmpi sgt, %i, %c5 : i32
    %acc_next = scf.if %cond -> (i32) {
      %t = arith.addi %acc, %i : i32
      scf.yield %t : i32
    } else {
      %f = arith.addi %acc, %c1 : i32
      scf.yield %f : i32
    }
    scf.yield %acc_next : i32
  }
  func.return %res : i32
}
```

### MLIR `cf`（降级为 CFG + Push 块参数）
```mlir
func.func @demo(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c5 = arith.constant 5 : i32
  cf.br ^cond(%c0, %c0 : i32, i32)
^cond(%i: i32, %acc: i32):
  %loop_cmp = arith.cmpi slt, %i, %n : i32
  cf.cond_br %loop_cmp, ^body, ^exit
^body:
  %if_cmp = arith.cmpi sgt, %i, %c5 : i32
  cf.cond_br %if_cmp, ^then, ^else
^then:
  %t = arith.addi %acc, %i : i32
  cf.br ^latch(%t : i32)
^else:
  %f = arith.addi %acc, %c1 : i32
  cf.br ^latch(%f : i32)
^latch(%acc_next: i32):
  %i_next = arith.addi %i, %c1 : i32
  cf.br ^cond(%i_next, %acc_next : i32, i32)
^exit:
  func.return %acc : i32
}
```

### LLVM IR（手写未优化 6 块原型；`-O1` 实际优化结果见 [demo_O1.ll](../experiments/demo-cfg-ssa/demo_O1.ll)）
```llvm
define i32 @demo(i32 %n) {
entry:
  br label %cond
cond:
  %i   = phi i32 [ 0, %entry ], [ %i_next, %latch ]
  %acc = phi i32 [ 0, %entry ], [ %acc_next, %latch ]
  %loop_cmp = icmp slt i32 %i, %n
  br i1 %loop_cmp, label %body, label %exit
body:
  %if_cmp = icmp sgt i32 %i, 5
  br i1 %if_cmp, label %then, label %else
then:
  %t = add i32 %acc, %i
  br label %latch
else:
  %f = add i32 %acc, 1
  br label %latch
latch:
  %acc_next = phi i32 [ %t, %then ], [ %f, %else ]
  %i_next   = add i32 %i, 1
  br label %cond
exit:
  ret i32 %acc
}
```

---

## 4. 关键细节速查 Q&A

| 疑问 | 结论 |
| :--- | :--- |
| Bril `lt`/`gt` 与 `.cond:` | 内置比较操作码（非变量名）；`loop_cmp = lt i n; br loop_cmp .body .exit;` ≡ `if (i < n) goto body; else goto exit;`。LLVM/MLIR 整数加 `s`/`u` 区分有/无符号，浮点加 `o` 排除 NaN。 |
| `scf.yield` 是什么？ | 结束 Region `{ }` 并把值交回外层的 Terminator（非协程、非 `return`）；分支由 `scf.if %cond -> (i32) { ... } else { ... }` 完成。 |
| `scf.for ... iter_args(...) -> (i32) : i32` | 区间左闭右开 `[0, n)`；`iter_args(%acc = %c0)` 跨轮传递累加值（由 `scf.yield` 递回，末轮给 `%res`）；`-> (i32)` 是返回值/`iter_args` 类型；末尾 `: i32` 是 `%i`/边界/步长类型（省略默认 `index`）。 |
| `%acc_next` 与 `%acc` 关系 | 命名无关（纯为 SSA 不重名）；数据流上计算 `%acc_next` 依赖本轮 `%acc`，且末尾 `scf.yield` 把 `%acc_next` 递回下一轮 `%acc`。 |
| Pull（`phi`）vs Push（Block Arguments） | 单次执行只经 1 条入边。`phi` 在汇合块门口查来源名单（Pull）；Block Arguments 在出口处直接把值当实参传给目标块（Push，方向与 Out-of-SSA 插 `mov` 一致）。 |
| `clang 20 -O1` 与 6 块原型差异 | 压缩为 3 块：① `if-else` 化简为 `select`（消除分支，对应 GPU `selp`）；② Loop Rotation 改为 `entry` 预判 + `do-while` 减少每轮跳转；③ `for.body` 头出现自环 `phi` 与出口 `%acc.0.lcssa`。 |

---

## 5. MLIR 常用 `方言名.操作名` 速查表

> 命名规律：**`方言名.操作名`** —— 算术末尾 `i`=整数 / `f`=浮点；比较谓词 `s`=有符号 / `u`=无符号 / `o`=有序浮点（排除 NaN）。

| 方言 | 常见操作 | 含义 |
| :--- | :--- | :--- |
| **`arith`** | `arith.constant` | 定义常量 |
| | `arith.addi` / `arith.addf`、`subi`/`subf`、`muli`/`mulf` | 整数 / 浮点加减乘 |
| | `arith.cmpi` / `arith.cmpf` | 整数 / 浮点比较（返回 `i1`） |
| **`func`** | `func.func` / `func.call` / `func.return` | 函数定义、调用、返回（Terminator） |
| **`scf`** | `scf.for` / `scf.if` / `scf.while` | 结构化循环与分支（保留 `{ }` 不拍扁） |
| | `scf.yield` | 结束 Region 并把结果交回外层（Terminator） |
| **`cf`** | `cf.br` / `cf.cond_br` / `cf.switch` | 扁平控制流跳转，可携 Block Arguments |
| **`llvm`** | `llvm.func` / `llvm.call` / `llvm.return` | LLVM 风格函数操作 |
| | `llvm.add` / `llvm.mul` / `llvm.load` / `llvm.store` | 1:1 对齐真 LLVM IR 的算子与访存 |
| | `llvm.br` / `llvm.cond_br` | 保留 Block Arguments，经 `mlir-translate` 翻为 `phi` |

> 常用张量与存储方言延伸：`tensor.*`（不可变值语义张量）、`memref.*`（带内存空间与布局的缓冲区，可挂 `#ub`/`#smem`）、`linalg.*`（`linalg.matmul` / `linalg.generic`）、`affine.*`（仿射下标循环 `affine.for`）。
