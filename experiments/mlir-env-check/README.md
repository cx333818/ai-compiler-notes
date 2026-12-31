# MLIR 工具链与 FileCheck 自动化测试环境复现与原理笔记（W1-N5）

> **定位**：提前为 W3–W4（MLIR Toy Tutorial）与 W5（`mini-llm-mlir-pass` 独立 C++ Out-of-tree Pass + 端到端真可执行 Lowering）排掉编译与环境雷区。  
> **实测验证环境**：Windows 11 + WSL2 `Ubuntu 22.04.5 LTS (jammy)`（`7.6 GiB RAM` / `cmake 3.22.1` / `ninja`）+ 官方预编译 **LLVM/MLIR 19.1.7**。

---

## 1. 宏观定位与环境选型

### 1.1 为什么学 MLIR？（今天做了什么）
- **核心痛点**：传统 LLVM IR 是单层标量/向量 IR，过于贴近底层机器——它**看不懂张量（Tensor）、矩阵乘（MatMul）、多维循环分块（Tiling）与 NPU/GPU 片上缓存（SRAM/UB/SMEM）语义**。
- **MLIR 的定位**：多层（Multi-Level）AI 编译器通用底座，允许在同一套框架里共存不同抽象层级的方言（`linalg` / `tensor` / `memref` / `scf` / `affine` / `cf` / `llvm`），再按需做**渐进式降级（Progressive Lowering）**。
- **今晚定位**：今天跑通最小 `.mlir` 变换 + `FileCheck` + Out-of-tree CMake，相当于嵌入式开发里的**「点亮第一颗 LED」**——不急着写复杂 C++ Pass，先把编译、调试、测试、导出四段工业工作流全线打通。

### 1.2 防爆内存铁律与安装优先级
> **铁律**：内存 `< 16 GB`（本机 WSL2 仅 `7.6 GiB`）**严禁本地源码编译 LLVM/MLIR**，单线程耗数小时且链接阶段必 OOM；任何单条方案卡壳超 40 min 立刻切 Docker 或预编译包。

1. **首选（本机实测 4 min 装通）**：Linux / WSL2 直接装 `apt.llvm.org` 官方预编译工具包与 `-dev` SDK。
2. **备选（无 root / 无法配 apt 源时）**：使用现成 LLVM/MLIR Docker 镜像。
3. **兜底（仅当无预编译包且服务器大内存时源码精简编译）**：
   ```bash
   cmake -G Ninja ../llvm \
     -DLLVM_ENABLE_PROJECTS=mlir \
     -DLLVM_TARGETS_TO_BUILD="X86;NVPTX" \
     -DCMAKE_BUILD_TYPE=Release \
     -DLLVM_ENABLE_LLD=ON \
     -DLLVM_PARALLEL_LINK_JOBS=2
   ```
   - `Release`（避开 Debug 几十 GB 链接内存）、`lld`（降内存提速）、`LLVM_ENABLE_PROJECTS=mlir`（不编无关子项目）、`X86;NVPTX`（只编 CPU+GPU 后端）、`LLVM_PARALLEL_LINK_JOBS=2`（限制并发链接防 OOM）。

---

## 2. 一键安装命令（WSL2 / Ubuntu 22.04 `jammy`，LLVM/MLIR 19）

在 **WSL2 Linux 终端**（非 Windows PowerShell）中执行：

```bash
# 1. 添加 LLVM 19 官方 apt 源
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | sudo tee /etc/apt/keyrings/apt.llvm.org.asc > /dev/null
echo "deb [signed-by=/etc/apt/keyrings/apt.llvm.org.asc] https://apt.llvm.org/jammy/ llvm-toolchain-jammy-19 main" | sudo tee /etc/apt/sources.list.d/llvm-19.list

# 2. 安装运行工具 + Out-of-tree C++ 开发 SDK
sudo apt update
sudo apt install -y mlir-19-tools libmlir-19-dev llvm-19-tools llvm-19-dev llvm-19 clang-19 lld-19

# 3. 将无后缀工具目录加入 PATH（直接敲 mlir-opt / FileCheck / mlir-translate）
grep -qxF 'export PATH="/usr/lib/llvm-19/bin:$PATH"' ~/.bashrc || echo 'export PATH="/usr/lib/llvm-19/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

| 包名 / 路径 | 提供内容 | 用途 |
| :--- | :--- | :--- |
| `mlir-19-tools` | `mlir-opt`、`mlir-translate`、`mlir-tblgen`、`mlir-cpu-runner` | Pass 管线驱动、导出 LLVM IR、TableGen 代码生成 |
| `libmlir-19-dev` | `/usr/lib/llvm-19/lib/cmake/mlir/MLIRConfig.cmake`、头文件、库 | W3–W5 Out-of-tree CMake `find_package(MLIR)` 核心依赖 |
| `llvm-19-tools` | `FileCheck`、`not`、`count`、`split-file` | 自动化 IR 回归测试 |
| `llvm-19-dev` + `llvm-19` | `/usr/lib/llvm-19/lib/cmake/llvm/LLVMConfig.cmake`、`llc`、`lli` | `MLIRConfig.cmake` 上游依赖 + 后端编译/解释执行 |
| `clang-19` + `lld-19` | `clang`/`clang++`、`ld.lld` | 编译 C++ Pass 与链接 Lower 后的真可执行代码 |

> **避坑备注**：实测 CMake 配置时可能提示缺少可选依赖 `zlib` / `zstd` / `libedit`（链接 `MLIRIR`/`MLIRSupport` 不受影响）；若 W5 链接 LLVM 压缩相关库报错，补装 `sudo apt install -y zlib1g-dev libzstd-dev libedit-dev` 即可。

---

## 3. 工具链定位与 MLIR 4 步编译链路

### 3.1 三个核心工具的分工（厂内加工机 vs 自动阅卷机 vs 出厂海关）
- **`mlir-opt`（改写 IR 的加工机）**：输入 `.mlir`、输出**还是 `.mlir`**，始终停留在 MLIR 内部（涵盖方言内优化与跨方言渐进 Lowering）；加 `--mlir-print-ir-after-all` 可打印每个 Pass 执行完的 IR 快照，逐 Pass 追踪演化。
- **`FileCheck`（按顺序逐条核对输出的自动阅卷机）**：通过管道 `|` 接收 `mlir-opt` 的标准输出，对照测试文件里的 `// CHECK*` 注释逐行校验。**同一份 `.mlir` 文件同时充当两重角色**——对 `mlir-opt` 而言 `//` 是注释只读 IR 代码，对 `FileCheck` 而言只读 `// CHECK*` 阅卷规则。
- **`mlir-translate`（跨出 MLIR 边界的翻译官）**：负责 **MLIR ↔ 外部非 MLIR 表示** 的转换。最核心的是 `--mlir-to-llvmir`，把 `llvm` 方言翻译为**标准 LLVM IR（`.ll`）**（Block Arguments 在此步骤翻回 `phi`），之后才能交给 `clang` / `llc` 生成真机器码。

### 3.2 MLIR 完整 4 步编译链路
```text
Step 1: 高层优化（mlir-opt）
  arith / scf / linalg  ──[--canonicalize --cse ...]──>  优化后的高层 MLIR
        │
Step 2: 渐进 Lowering 到 llvm 方言（mlir-opt）
  scf ──[--convert-scf-to-cf]──> cf ──[--convert-*-to-llvm --reconcile-unrealized-casts]──> llvm 方言（仍是 MLIR，保留 Block Arguments）
        │
Step 3: 跨界导出标准 LLVM IR（mlir-translate）
  llvm 方言  ──[mlir-translate --mlir-to-llvmir]──>  标准 LLVM IR (.ll，Block Arguments 翻出 phi)
        │
Step 4: 后端编译与链接（clang / llc / lld）
  .ll  ──[clang -O2 / llc]──>  真 CPU / GPU 机器码与可执行程序（W5 allclose + Benchmark 出口）
```

---

## 4. `basic_passes.mlir` 等价 C++ 对照、实测 IR 与底层机制串联（Day 1–2）

### 4.1 `basic_passes.mlir` 等价 C++ 对照
```cpp
// 用例 1（正例）：常量折叠 + CSE 合并重复表达式
int fold_and_cse(int x) {
  int c2 = 2, c3 = 3;
  int c5 = c2 + c3;   // --canonicalize: fold(2+3 -> 5)，c2/c3 连锁被删
  int a  = x + c5;
  int b  = x + c5;    // --cse: 复用 a 并删除 b
  return a * b;       // 最终等价于 int t = x + 5; return t * t;
}

// 用例 2（反例 Negative Test）：输入不同，绝不能误合并
int no_cse_different_inputs(int x, int y) {
  int a = x + 1;
  int b = y + 1;      // 与 a 操作数不同，CSE 必须保留两条加法
  return a * b;
}

// 用例 3（正例）：Day 1 菱形分支，从结构化 scf.if 降级为扁平 cf + Block Argument
int scf_if_to_cf(int a, bool cond) {
  int res;
  if (cond) res = a + a;
  else      res = a * a;
  return res;
}
```

### 4.2 实测变换结果汇总

| 用例函数 | 输入特征 | `--canonicalize --cse --convert-scf-to-cf` 实测输出 | 验证目的 |
| :--- | :--- | :--- | :--- |
| `@fold_and_cse` | `2+3`、两次 `x+c5`、再相乘 | `%c5_i32 = arith.constant 5`；仅 1 条 `%0 = arith.addi`；`arith.muli %0, %0` | 正例：常量折叠 + CSE 生效 |
| `@no_cse_different_inputs` | `%x+1` 与 `%y+1` | 保留两条独立 `arith.addi`，`arith.muli %0, %1` | 反例：确保 CSE 不误合并不同输入 |
| `@scf_if_to_cf` | 菱形 `scf.if` + `scf.yield` | `cf.cond_br` + `^bb1`/`^bb2` 携参跳转 + `^bb3(%2: i32)` Block Argument | 正例：结构化控制流降级为 CFG；经 `mlir-translate` 翻成真 `phi i32` |

### 4.3 底层机制串联 Day 1–2（为什么它们真的消失了？）
1. **常量折叠为何连带删掉 `%c2` 和 `%c3`？（SSA Def-Use 链 + RAUW + Trivial DCE）**
   - `--canonicalize` 对 `%c5 = arith.addi %c2, %c3` 调用 `fold(2 + 3 → 5)`，物化出新常量 `%c5_i32 = arith.constant 5`。
   - 执行 **RAUW（Replace All Uses With）** 把所有用到旧 `%c5` 的地方改成 `%c5_i32` 并删除旧 `arith.addi`。
   - 由于 SSA 维护了显式 **Def-Use 链表**，`%c2` 与 `%c3` 的 `use_empty()` 瞬间以 $O(1)$ 归零；又因为 `arith.constant` 无副作用（Pure / Speculatable），立刻触发 **Trivial DCE** 将 `%c2`、`%c3` 连锁删掉。
2. **CSE 为何能安全删掉 `%b`？（SSA 不可变性 + 支配树作用域哈希表）**
   - CSE 按 **支配树（DomTree，对应 Day 2 `p7.md`）做 DFS 遍历**，维护一个**作用域哈希表（Scoped Hash Table）**（进块开新作用域、出块弹出，保证表中所有值都严格支配当前点）。
   - 因为 SSA 值定义后**永不可变**，当扫描到 `%b = arith.addi %x, %c5` 时，直接查表命中同操作码、同操作数的 `%a` → 执行 **RAUW** 用 `%a` 替换 `%b` 的全部使用（`arith.muli %a, %b` 变为 `arith.muli %a, %a`）并删掉 `%b`。

### 4.4 `scf` vs `cf` 区别与 `^bb3 → cf.br ^bb4` 现象（职责分离与 Pass 顺序）
- **`scf` vs `cf`**：`scf` 保留结构化控制流（`scf.if` / `scf.for` 的嵌套 `{ }`），便于中端直接做循环分块/融合/展开；`cf` 拍扁为基本块与显式跳转（`cf.cond_br` / `cf.br` + Block Arguments），贴近底层 CFG。
- **为什么 `--canonicalize --cse --convert-scf-to-cf` 后多出一个多余空跳转 `^bb3(%2: i32): cf.br ^bb4`？**
  - Lowering Pass 遵循**职责分离（Separation of Concerns）**：`--convert-scf-to-cf` 只负责按固定、绝对安全的机械模板把 `scf.if` 拆成 `then`/`else`/`merge` 块再接回原后续块（`^bb4`），不顺手做控制流化简，避免 Lowering 逻辑与优化逻辑耦合出 Bug。
- **Pass 顺序实测验证**：如果在 `--convert-scf-to-cf` **后面再跑一遍 `--canonicalize`**，多余的 `^bb4` 立刻被合并消除：
  ```mlir
  // 仅前置 canonicalize（--canonicalize --cse --convert-scf-to-cf）：
  ^bb3(%2: i32):  // 2 preds: ^bb1, ^bb2
    cf.br ^bb4
  ^bb4:  // pred: ^bb3
    return %2 : i32

  // 尾部再追加一次 canonicalize（--canonicalize --cse --convert-scf-to-cf --canonicalize）：
  ^bb3(%2: i32):  // 2 preds: ^bb1, ^bb2
    return %2 : i32
  ```
  > 工程启示：**Pass 管线顺序直接影响产出 IR 质量**，工业编译器通常在每个 Lowering 阶段后都会穿插一轮 `canonicalize` + `cse` 清理机械降级留下的冗余胶水代码。

---

## 5. `FileCheck` 自动阅卷 4 条直观规则与红灯反证

`FileCheck` 采用**单向游标流式匹配**（从头往下扫，不回头）。

| 指令 | 直观规则 | 防误报原理 / 写法要点 |
| :--- | :--- | :--- |
| **`CHECK-LABEL:`** | **给每个函数砌一道墙** | 先按函数名把输出切隔间：既防函数 A 漏匹配时越界偷匹配函数 B 导致**假绿灯**（且报错能精准定在对应函数），又防函数 A 的 `CHECK-NOT` 撞进函数 B 导致**假红灯**。注：`CHECK-LABEL` 行本身不能定义变量，函数参数捕获写在紧接的下一行 `CHECK-SAME:`。 |
| **`CHECK:` vs `CHECK-NEXT:`** | **由下面那条决定能否跳行** | `CHECK:` 允许跳过中间不关心的行向后找；`CHECK-NEXT:` 强制要求必须紧贴上一条匹配的**下一行**出现，中间不能夹任何行。 |
| **`CHECK-NOT:`** | **巡逻相邻两条 `CHECK` 之间的夹缝** | 摆放口诀：**按“万一优化坏了，多余/非法指令会出现在哪”来放**。例：验证 CSE 消掉第 2 条 `arith.addi`，必须把 `CHECK-NOT: arith.addi` 夹在第一条 `arith.addi` 和 `arith.muli` **中间**（放在第一条 `addi` 上面永远抓不到第 2 条 `addi`！）。 |
| **`%[[VAR:.+]]` / `%[[VAR]]`** | **抓 SSA 编号并锁死 Def-Use** | MLIR 会重编号变量名（`%x/%a` 变成 `%arg0/%0`），严禁写死 `%0`；捕获并反向引用（如 `arith.muli %[[ADD]], %[[ADD]]`）既防测试变脆，又严格校验两个操作数必须指向同一个 SSA 值。 |

### 红灯反证（确认测试不是永远绿灯的空壳）
故意去掉 `--cse` 运行 `mlir-opt --canonicalize --convert-scf-to-cf basic_passes.mlir | FileCheck basic_passes.mlir`，实测返回非 0 并精准拦截：
```text
error: CHECK: expected string not found in input
// CHECK: %[[MUL:.+]] = arith.muli %[[ADD]], %[[ADD]] : i32
note: with "ADD" equal to "0"
note: possible intended match here:  %2 = arith.muli %0, %1 : i32
```
且 `FileCheck` 的搜索波浪线精准停在下一函数 `func.func @no_cse_different_inputs` 门口，直观验证了 `CHECK-LABEL` 的隔间效果。

---

## 6. 一键验收命令与 W3–W5 Out-of-tree CMake 模板

### 6.1 常用复现与调试命令
```bash
# 1. 一键全项自检（工具版本 + CMake SDK + FileCheck + mlir-translate 导出 phi）
bash experiments/mlir-env-check/verify.sh

# 2. 逐 Pass 打印演化过程（调试利器）
mlir-opt --canonicalize --cse --convert-scf-to-cf --mlir-print-ir-after-all \
  experiments/mlir-env-check/basic_passes.mlir

# 3. 对比 Pass 顺序：尾部再加 --canonicalize 消除多余 ^bb4
mlir-opt --canonicalize --cse --convert-scf-to-cf --canonicalize \
  experiments/mlir-env-check/basic_passes.mlir

# 4. 单独跑 FileCheck 绿灯回归测试（exit 0）
mlir-opt --canonicalize --cse --convert-scf-to-cf experiments/mlir-env-check/basic_passes.mlir \
  | FileCheck experiments/mlir-env-check/basic_passes.mlir

# 5. 红灯反证：去掉 --cse 观察 FileCheck 拦截报错（exit 1）
mlir-opt --canonicalize --convert-scf-to-cf experiments/mlir-env-check/basic_passes.mlir \
  | FileCheck experiments/mlir-env-check/basic_passes.mlir

# 6. 提前预演 W5 出口：导出标准 LLVM IR（亲眼看到 Block Argument -> phi i32）
mlir-opt --canonicalize --cse --convert-scf-to-cf \
  --convert-cf-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts experiments/mlir-env-check/basic_passes.mlir \
  | mlir-translate --mlir-to-llvmir
```

### 6.2 为什么 W3–W5 用 Out-of-tree CMake（`-DMLIR_DIR`）？
- **不放进 LLVM 源码树重编的原因**：LLVM+MLIR 达数百万行 C++，In-tree 强耦合、全量编译耗数小时且 7.6 GiB 内存直接 OOM。
- **Out-of-tree 思路**：通过 `find_package(MLIR REQUIRED CONFIG)` 读取 `/usr/lib/llvm-19/lib/cmake/mlir/MLIRConfig.cmake`，把预编译好的 MLIR 当作外部 SDK（头文件 + 库 + `mlir-tblgen`）使用；独立维护 `mini-llm-mlir-pass` 仓库，改自己几百行 C++ Pass 仅需**秒级增量编译**（本机实测 `probe.cpp` + `MLIRIR` 已验证编译运行通过）。

```cmake
cmake_minimum_required(VERSION 3.20)
project(my-mlir-pass LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)

find_package(MLIR REQUIRED CONFIG)
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})

add_executable(my_tool main.cpp)
target_link_libraries(my_tool PRIVATE MLIRIR MLIRSupport)
```

```bash
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir \
  -DCMAKE_C_COMPILER=/usr/lib/llvm-19/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/lib/llvm-19/bin/clang++ \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"
cmake --build build
```

---

## 7. 【保留问题】与 W1 周拷衔接

- **【保留问题】Triton / MLIR / TVM 的深层架构区别与适用边界**
  - *为何先挂账*：目前刚完成 TVM TensorIR/Relax（Day 4）与 MLIR 工具链点灯（Day 5），尚未亲手写过 Triton Kernel（W2）与 MLIR C++ Pass（W3–W5）。
  - *回看节点*：待 **W2 拆透 Triton（`FX → TTIR → TTGIR → LLVM IR → PTX → SASS`）**、**W3–W4 写完 MLIR Dialect/Pass** 后，再结合第一手工程体感系统对比三者在 IR 分层、自动化调度 vs 显式控制、硬件适配与生态落地上的深层差异。
- **W1-N6 周拷补考备忘**：闭卷脱稿讲清 ① `mlir-opt` vs `mlir-translate` 分界线；② `FileCheck` 防误报 4 件套；③ Out-of-tree CMake（`-DMLIR_DIR`）工程优势。
