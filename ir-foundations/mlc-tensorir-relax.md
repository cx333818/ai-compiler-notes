# MLC 四大抽象、TensorIR 循环变换与 Relax 图融合（W1-Day 4）

> **衔接前置**：默认已掌握 Day 1（CFG / SSA / Block Args / Out-of-SSA）、Day 2（[`p5.md`](p5.md) 数据流 / Liveness / UB 复用 4 条件、[`p7.md`](p7.md) `Dom` / `DF` / LICM）与 Day 3（[`loop-regalloc.md`](loop-regalloc.md) 循环 4 件套 / RAW·WAR·WAW 依赖 / Register Spill）。本篇压缩速通 MLC.ai 第 1–4 & 9 讲核心，**全篇按 C / CUDA / Ascend C 硬件直觉展开**，并在本地官方稳定版 `apache-tvm 0.27.0.post1`（Python 3.10，零源码编译）全绿复现。
>
> **核心收口（Day 4 闭环）**：
> 1. **四大抽象 + `IRModule`**：开发态与部署态分离，把计算图（Relax）与张量程序（TensorIR）装进同一个 `IRModule`，现实工程中与厂商调优库（cuBLAS / ACLNN）互补而非对立；
> 2. **TensorIR 循环级变换**：实操 `MatMul + ReLU` 的 `split + reorder + reverse_compute_at + parallel + decompose_reduction`，实测 `512×512 FP32` 达 **`67.93×`** 加速，并用 `CompactBufferAllocation` 亲眼验证中间矩阵 `Y` 从 **`(512, 512) = 1 MB`** 压缩到 **`(1, 8) = 32 B`**；
> 3. **Relax 图级融合 + HBM 定量算账**：跑通 `LegalizeOps → AnnotateTIROpPattern → FuseOps → FuseTIR` 全链，劈清「图级分堆打包 vs 循环级块内消融」分工，完成 `Linear + Bias + ReLU` 多场景 HBM 字节账与 2 个负优化反例分析。

---

## 1. 四大抽象全局观与 TVMScript 核心语法（Part 1 精要）

### 1.1 开发态 vs 部署态分离 & 编译器的两类动作
- **三阶段链路**：`开发态（PyTorch 研发训练） → 编译期（MLC 图优化 + 循环调度 + 代码生成） → 部署态（脱离 Python 的轻量 Runtime + 融合机器码/库调用）`。
  - *昇腾实例对照*：训练导出 `ONNX`（纯计算图图纸，非机器码）→ `atc` 离线编译生成 `.om` → `ACL` 运行时加载执行。
- **MLC 两个基本元素**：**张量（Tensor，数据）** + **张量函数（Tensor Function，计算）**。
- **编译器全部两类动作**：
  1. **同层变换（Transformation）**：不降抽象层，做等价改写提速（Relax→Relax 图融合、TensorIR→TensorIR 的 Tiling/Fusion）；
  2. **跨层降维（Lowering）**：逐层翻译到底层（Relax → TensorIR → LLVM IR / CUDA PTX / NPU 指令）。

### 1.2 四大抽象层级 × CUDA / Ascend C 硬件映射

```text
  [L1] 计算图 (Graph / Relax)          ← 跨算子拓扑、动态 Shape、图级融合决策、全局内存规划
        ├──────────────────────────────┐
        ▼                              ▼
  [L2] 张量程序 (TensorIR)       [L3] 外部算子库 (Operator Libs)
        │  Tiling/Reorder/Fusion       大 GEMM / FlashAttn 直接走厂商汇编级调优库
        │  SMEM/UB 搬运、线程绑定       (cuBLAS / cuDNN / CANN ACLNN)
        ▼
  [L4] 硬件原语 (Hardware Primitives / Tensorize)
           内层固定小循环直接替换为微指令：GPU Tensor Core (mma.sync) / 昇腾 Cube (Mmad) / AVX-512
```

- **`IRModule` 统一容器**：把高层 `@R.function`（Relax）和底层 `@T.prim_func`（TensorIR）放在同一个模块里，消除传统编译器“图与算子割裂、图把算子当黑盒”的痛点。
- **DPS（Destination Passing Style，目标传递风格）**：底层 `PrimFunc` 没有 `return`，输出张量作为最后一个参数从外部传入——把“算什么”与“显存谁分配”解耦，使上层图编译器能基于 Day 2 的 **Liveness** 做静态内存池复用，杜绝算子内 `cudaMalloc`。

### 1.3 `T.axis.spatial` vs `T.axis.reduce` 与 `with T.init()`

| 维度 | `T.axis.spatial`（空间轴，如 `vi, vj`） | `T.axis.reduce`（归约轴，如 `vk`） |
| :--- | :--- | :--- |
| **写地址特征** | 不同迭代写向**互不重叠**的输出单元 `Y[vi, vj]` | 所有迭代反复读写**同一个**输出单元 `Y[vi, vj]` |
| **循环携带依赖** | **无**（迭代间独立） | 存在跨迭代 **`RAW` + `WAW`** 依赖（强行无锁并行必发数据竞争/写覆盖） |
| **合法变换与并行** | 可任意切分、换序、直接无锁并行（`T.parallel` / `blockIdx` / `threadIdx`） | **严禁直接无锁并行**；若业务遇大 $K$ 小 $M,N$（如 Decode GEMV）必须并行 $K$ 维，工程采用 **Split-K（TensorIR `rfactor`）**：各线程/块分段私有累加到独立局部槽位，再做**二次归约**（树形归约 / Warp Shuffle / 二阶段 Kernel 或低竞争 `atomicAdd`） |

- **`with T.init():` 的本质**：把“仅在逻辑 `vk == 0` 时清零”的语义与外层循环位置解耦，防止后续 `reorder(i, k, j)` 或 `split(k)` 时把清零卡死在循环外或放错位置导致结果清零覆写。
- **`T.reads` / `T.writes`**：显式暴露每个 `T.sblock` 的读写区域，供调度器直接做 `RAW/WAR/WAW` 合法性检查。
- **TVM 0.27 命名备忘**：官方 `apache-tvm 0.27.0.post1` 使用 `from tvm.script import tirx as T`、`import tvm.s_tir`、`@T.prim_func(s_tir=True)`、`T.sblock`、`T.sblock_alloc_buffer`、`tvm.s_tir.Schedule`、`sch.get_sblock`，语义与 MLC.ai 教材里的 `tir` / `T.block` / `T.alloc_buffer` / `tvm.tir.Schedule` 完全等价。

---

## 2. TensorIR 手动变换实操：`MatMul + ReLU`（Part 2 详录）

### 2.1 一键复现脚本与运行命令
- **脚本位置**：[`experiments/mlc-tensorir-relax/mm_relu_schedule.py`](../experiments/mlc-tensorir-relax/mm_relu_schedule.py)
- **测试规模**：`A(512, 512) @ B(512, 512) -> Y(512, 512) -> ReLU -> C(512, 512)`，`float32`（中间矩阵 `Y` 占 `512 × 512 × 4 B = 1 MB`，远超单核 L1/L2 Cache）。
- **本机一键复现命令**（PowerShell / VS Code 终端）：
  ```powershell
  & 'C:\Users\CHENXUN\AppData\Local\Programs\Python\Python310\python.exe' .\experiments\mlc-tensorir-relax\mm_relu_schedule.py
  ```

### 2.2 Before / After TVMScript 逐阶段演化对照

#### Stage 0｜Baseline（原始两段独立循环）
- **性能 2 大病根**：
  1. 最内层循环是 `k`，`B[vk, vj]` **按列跨步跳读（Stride = 512）**，疯狂 Cache Miss；
  2. 中间矩阵 `Y`（`1 MB`）在循环 1 全部写回主存后早被挤出 L1/L2，循环 2 做 ReLU 只能重新冷读主存。

```python
@T.prim_func(s_tir=True)
def mm_relu(A: T.Buffer((512, 512), "float32"),
            B: T.Buffer((512, 512), "float32"),
            C: T.Buffer((512, 512), "float32")):
    T.func_attr({"tirx.noalias": True})   # 等价 C 的 __restrict__
    Y = T.sblock_alloc_buffer((512, 512)) # 1 MB 完整中间矩阵
    for i, j, k in T.grid(512, 512, 512):
        with T.sblock("Y"):
            vi, vj, vk = T.axis.remap("SSR", [i, j, k])
            T.reads(A[vi, vk], B[vk, vj])
            T.writes(Y[vi, vj])
            with T.init():
                Y[vi, vj] = T.float32(0.0)
            Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
    for i, j in T.grid(512, 512):
        with T.sblock("C"):
            vi, vj = T.axis.remap("SS", [i, j])
            T.reads(Y[vi, vj])
            T.writes(C[vi, vj])
            C[vi, vj] = T.max(Y[vi, vj], T.float32(0.0))
```

#### Stage 1a + 1b｜`split(j, [None, 8])` + `reorder(j0, k, j1)`（Tiling 分块换序）
- **调度操作**：
  ```python
  j0, j1 = sch.split(j, factors=[None, 8])  # 内层块宽=8，外层块数自动推导 512/8=64
  sch.reorder(j0, k, j1)                    # 把 k 提到 j1 外面
  ```
- **After TVMScript 关键变化**：
  ```python
  for i, j_0, k, j_1 in T.grid(512, 64, 512, 8):
      with T.sblock("Y"):
          vi = T.axis.spatial(512, i)
          vj = T.axis.spatial(512, j_0 * 8 + j_1)  # 仅改绑定表达式，块内公式纹丝不动！
          vk = T.axis.reduce(512, k)
          ...
  ```
- **硬件收益**：最内层 `j_1 (0..8)` 连续变化，`B[vk, j_0*8 + j_1]` 变成**连续按行访存**，Cache 命中率大幅上升（`95.367 ms → 44.430 ms`，**`2.15×`**）。

#### Stage 2｜`reverse_compute_at(block_C, j0)`（循环级融合）
- **调度操作**：把**消费者** `block_C`（ReLU）反向塞进**生产者** `block_Y`（MatMul）的 `j0` 循环内部。
- **After TVMScript 关键变化**：
  ```python
  for i, j_0 in T.grid(512, 64):
      for k, j_1 in T.grid(512, 8):
          with T.sblock("Y"):
              vi = T.axis.spatial(512, i)
              vj = T.axis.spatial(512, j_0 * 8 + j_1)
              vk = T.axis.reduce(512, k)
              ...
      for ax0 in range(8):                         # ReLU 钻进 j_0 内部！
          with T.sblock("C"):
              vi = T.axis.spatial(512, i)
              vj = T.axis.spatial(512, j_0 * 8 + ax0)
              T.reads(Y[vi, vj])
              T.writes(C[vi, vj])
              C[vi, vj] = T.max(Y[vi, vj], T.float32(0.0))
  ```
- **硬件收益**：耗时再腰斩（`44.430 ms → 20.184 ms`，相对 Baseline **`4.72×`**）。

#### Stage 3｜`parallel(i)` + `decompose_reduction(block_Y, k)`（多核并行 + 初始化外提）
- **调度操作**：先对最外层空间轴 `i` 开启 CPU 多核无锁并行，再把 `with T.init()` 拆成独立循环 `Y_init` 放到 `k` 循环之前（避免内层 `k` 每次判断 `if k == 0`）。
- **After TVMScript 关键变化**：
  ```python
  for i in T.parallel(512):                        # 空间轴无锁并行
      for j_0 in range(64):
          for j_1_init in range(8):                # 独立清零块（在 k 循环外）
              with T.sblock("Y_init"):
                  ...
                  Y[vi, vj] = T.float32(0.0)
          for k, j_1 in T.grid(512, 8):            # 纯乘加更新块
              with T.sblock("Y_update"):
                  ...
                  Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
          for ax0 in range(8):
              with T.sblock("C"):
                  ...
                  C[vi, vj] = T.max(Y[vi, vj], T.float32(0.0))
  ```

### 2.3 核心铁证：`reverse_compute_at` 如何彻底消除中间 Buffer 写回主存？

尽管 Stage 2/3 表面仍写着 `Y = T.sblock_alloc_buffer((512, 512))`，但在后端 Lower 依次经过 **`PlanAndUpdateBufferAllocationLocation`（按读写 LCA 下沉分配位置） → `ConvertBlocksToOpaque` → `CompactBufferAllocation`（按实际访问区压缩形状）** 后，实测对比铁证如下：

| 对比情况 | 经 `CompactBufferAllocation` 后 `Y` 的真实分配 | 内存占用 & 物理落点 |
| :--- | :--- | :--- |
| **未加 `reverse_compute_at`**<br>*(实测反证：注释掉融合行)* | `Y = T.sblock_alloc_buffer((512, 512))`（仍在 `root` 外层） | **`1,048,576 B (1 MB)`**；跨两个大循环活跃，无法压缩，必须落盘主存/HBM |
| **加了 `reverse_compute_at(C, j0)`**<br>*(正例实测输出)* | `for i in T.parallel(512):`<br>&nbsp;&nbsp;`for j_0 in range(64):`<br>&nbsp;&nbsp;&nbsp;&nbsp;**`Y = T.sblock_alloc_buffer((1, 8))`** | **`32 B`（8 个 float）**；Liveness 锁死在 `j_0` 单次迭代内，直接驻留 **CPU 寄存器 / L1 栈槽**，算完立刻喂给 ReLU，**彻底不写回主存**（等价 CUDA SGEMM 的线程私有累加器 `float acc[8]`） |

### 2.4 本机实测耗时对比表 & Tile 宽度消融实验

环境：本机 Windows CPU，`apache-tvm 0.27.0.post1`，`512 × 512 float32`，全部版本通过 `np.testing.assert_allclose(..., rtol=1e-4, atol=1e-4)`：

| 阶段（Schedule Stage） | `allclose` 校验 | 平均耗时 (ms) | 相对 Baseline 加速比 | 核心加速来源 |
| :--- | :---: | :---: | :---: | :--- |
| **0. Baseline (Naive)** | ✅ PASS | `95.367` | `1.00×` | `B` 跨步跳读 + `Y(1 MB)` 主存往返 |
| **1. Tiled (`split` + `reorder`, `TILE_J=8`)** | ✅ PASS | `44.430` | **`2.15×`** | `B[k, j_0*8+j_1]` 改为连续行读，改善 Cache 命中 |
| **2. Tiled + Fused (`reverse_compute_at`)** | ✅ PASS | `20.184` | **`4.72×`** | `Y` 从 `1 MB` 压成 `32 B` 进寄存器/L1，消除主存读写 |
| **3. +`parallel(i)` +`decompose_reduction` (`TILE_J=8`)** | ✅ PASS | `2.855` | **`33.40×`** | 多核空间并行 + 消除内层 `k==0` 分支判断 |
| **3b. Stage 3 消融：`TILE_J = 16`** | ✅ PASS | `1.937` | **`49.23×`** | 16 float = **64 B，刚好对齐整条 CPU Cache Line** |
| **3b. Stage 3 消融：`TILE_J = 32`** | ✅ PASS | `1.404` | **`67.93×`** | 两条 Cache Line + 足够独立累加器隐藏 FMA 流水线延迟 |

> **边界提示**：`TILE_J` 从 `8 → 16 → 32` 持续提速，但不能无限放大——一旦超出硬件向量寄存器数量（如推到 `256`），就会触发 Day 3 学过的 **Register Spill** 导致耗时反升。

### 2.5 实操踩出的 2 个“合法性安检门”活教材
1. **强行对归约轴 `k` 无锁并行（`sch.parallel(k)`）**：直接触发 TVM `ScheduleError` 报错拦截，证明调度器会依据 `T.axis.reduce` + `T.reads/writes` 强制阻断跨迭代 RAW/WAW 数据竞争。
2. **调度顺序依赖（先 `decompose_reduction` 再 `parallel(i)` 报错）**：
   - 报错信息核心：`Y_update is neither a local complete block nor a local reduction block (violates condition #1: The block has the init statement)`。
   - **原因**：`decompose_reduction` 把 `with T.init()` 拆走后，`Y_update` 变成无初始化标记的普通读-改-写块，不再满足完整性证明条件；因此**必须先 `parallel(i)`，最后再 `decompose_reduction`**。

---

## 3. Relax 图级融合 + HBM 访存定量算账（Part 3 详录）

### 3.1 一键复现脚本与 Relax 四步融合真实 IR
- **脚本位置**：[`experiments/mlc-tensorir-relax/relax_fuse_demo.py`](../experiments/mlc-tensorir-relax/relax_fuse_demo.py)
- **模型子图**：`Linear + Bias + ReLU`，维度 `x(128, 1024) @ w(1024, 4096) + b(4096,) -> (128, 4096)`（`float16`）。
- **本机一键复现命令**：
  ```powershell
  & 'C:\Users\CHENXUN\AppData\Local\Programs\Python\Python310\python.exe' .\experiments\mlc-tensorir-relax\relax_fuse_demo.py
  ```

#### 编译器 4 个 Pass 逐步演化实录（本机实测输出精简版）

1. **Step 0｜原始计算图（`with R.dataflow():`）**
   - `R.dataflow()` 划定**纯数据流无副作用区域**（块内无 IO/无改全局状态，`lv0`/`lv1` 为局部量，仅 `R.output(gv)` 对外可见），允许安全做图融合与死代码消除。
   ```python
   with R.dataflow():
       lv0 = R.matmul(x, w)
       lv1 = R.add(lv0, b)
       gv  = R.nn.relu(lv1)
       R.output(gv)
   ```
2. **Step 1｜`LegalizeOps`（图算子降维为独立底层调用）**
   - 生成 `matmul`、`add`、`relu` **3 个独立 `@T.prim_func`**，图内变为 **3 次独立 `R.call_tir`**（等价发射 **3 个独立 CUDA Kernel**，每次中间结果都写回 HBM）。
   ```python
   lv0 = R.call_tir(cls.matmul, (x, w),  out_ty=R.Tensor((128, 4096), dtype="float16"))
   lv1 = R.call_tir(cls.add,    (lv0, b), out_ty=R.Tensor((128, 4096), dtype="float16"))
   gv  = R.call_tir(cls.relu,   (lv1,),  out_ty=R.Tensor((128, 4096), dtype="float16"))
   ```
3. **Step 2｜`AnnotateTIROpPattern` + `FuseOps`（图级融合：打标签 + 打包子图）**
   - 自动分析每个 `PrimFunc` 的访存与归约模式并打上 `op_pattern` 属性：
     - `matmul` → `"op_pattern": 4`（`kOutEWiseFusable`，规约主算子，输出端允许融逐元素算子）
     - `add` → `"op_pattern": 0`（`kElemWise` / 广播逐元素可融）
     - `relu` → `"op_pattern": 0`（`kElemWise` 逐元素可融）
   - `FuseOps` 按支配关系与单消费者规则把 3 者打包成 1 个私有子图函数 `cls.fused_matmul_add_relu(x, w, b)`。
4. **Step 3｜`FuseTIR`（合并为单个 `PrimFunc`，交棒给 TensorIR）**
   - `main` 里只剩 **1 次 `R.call_tir(cls.fused_matmul_add_relu, ...)`**！
   - **但关键观察**：`fused_matmul_add_relu` 内部此时**仍然包含 3 段独立循环 + 2 个完整尺寸中间缓冲** `matmul_intermediate(128, 4096)` 和 `T_add_intermediate(128, 4096)`——必须交由 Part 2 的 TensorIR 循环调度（`reverse_compute_at` + `CompactBufferAllocation`）去真正消灭！

### 3.2 图级融合（Relax）vs 循环级融合（TensorIR）分工边界

| 对比维度 | 图级融合（Relax：`FuseOps` + `FuseTIR`） | 循环级融合（TensorIR：`split` + `reorder` + `reverse_compute_at`） |
| :--- | :--- | :--- |
| **抽象视野** | **宏观全图视角**（算子 DAG 拓扑、`op_pattern`、单/多消费者分叉、动态 Shape） | **微观函数内视角**（单个 `PrimFunc` 内的多层循环、Buffer 区域与硬件层级） |
| **核心职责** | **分堆打包（划定 Kernel 边界）**：决定哪些算子合进同一个融合子图/函数、哪些重算子直接交外部库（cuBLAS），把多次 Kernel Launch 合并为 1 次 | **块内消融（真消 HBM 读写）**：调整循环嵌套与 Tiling，把消费者循环钻进生产者分块内部，缩小中间 Buffer 的 Liveness 并压缩进寄存器/SMEM/UB |
| **单独做够不够？** | 不够！`FuseTIR` 后函数内仍是并列多循环 + 大中间缓冲，不调度照样读写主存 | 不够！看不到跨算子的全图依赖，也无法决定是否绕开调优库 |
| **一句话总结** | 决定 **“谁和谁进同一个 Kernel 房间”** | 决定 **“进房间后怎么在寄存器里接力、不把中间数据落盘 HBM”** |

### 3.3 `Linear + Bias + ReLU` 融合前后 HBM/主存读写字节数算账表

算子链：$Y_1 = X @ W \;\to\; Y_2 = Y_1 + b \;\to\; C = \text{ReLU}(Y_2)$，精度 **`FP16`（2 Bytes/elem）**。

#### 账单 A｜逐 Kernel 拆账（基准场景：`M = 1024, K = 1024, N = 1024`，单张矩阵 = `2 MiB`，`b = 2 KiB` 近似略）

| 执行方案 | Kernel 拆分与 HBM 读/写明细 | 单 Kernel 流量 | 总 HBM 流量 | 中间张量浪费流量 |
| :--- | :--- | :---: | :---: | :---: |
| **未融合**<br>（3 个独立 Kernel） | ① `MatMul`：读 `X (2 MB)` + 读 `W (2 MB)` + **写 `Y1 (2 MB)`**<br>② `BiasAdd`：**读 `Y1 (2 MB)`** + 读 `b (~2 KB)` + **写 `Y2 (2 MB)`**<br>③ `ReLU`：**读 `Y2 (2 MB)`** + 写 `C (2 MB)` | `6 MB`<br>`4 MB`<br>`4 MB` | **`14 MB`**<br>*(精确 `14.002 MB`)* | **`8 MB`**<br>(`Y1` 写+读 `4 MB`<br>+ `Y2` 写+读 `4 MB`) |
| **完全融合**<br>（1 个融合 Kernel） | ① `Fused(MM+Bias+ReLU)`：读 `X (2 MB)` + 读 `W (2 MB)` + 读 `b (~2 KB)` + 写 `C (2 MB)`<br>*(中间 `Y1`/`Y2` 驻留寄存器/片上缓冲，零写回 HBM)* | `6 MB` | **`6 MB`**<br>*(精确 `6.002 MB`)* | **`0 MB`** |
| **对比结论** | **总流量减少倍数 = `14 / 6 = 2.33×`**（节省 **`8 / 14 = 57.1%`** HBM 读写 + 省掉 **2 次 Kernel Launch**） | — | **`2.33×` 下降** | **100% 消除** |

#### 账单 B｜多场景工程对比（为什么不能只看单一 Shape 谈融合收益？）

通用公式（单元素 $B$ 字节，忽略极小偏置向量 $N \cdot B$）：
- 未融合总流量：$T_{\text{unfused}} = B \cdot (MK + KN + 5MN)$
- 融合后总流量：$T_{\text{fused}} = B \cdot (MK + KN + MN)$
- 流量减少倍数：$\dfrac{T_{\text{unfused}}}{T_{\text{fused}}} = \dfrac{MK + KN + 5MN}{MK + KN + MN}$

| 推理场景 | 典型 Shape（`FP16`, `B=2`） | 未融合流量 | 融合后流量 | HBM 减少倍数 | 真实性能瓶颈 & 工程决策洞察 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **中规模方阵（手算基准）** | `M=1024, K=1024, N=1024` | `14.00 MB` | `6.00 MB` | **`2.33×`**（省 `57.1%`） | 输入、权重、输出同量级，融合省带宽收益显著 |
| **Prefill 大 Batch FFN** | `M=4096, K=1024, N=4096` | `176.00 MB` | `48.00 MB` | **`3.67×`**（省 `72.7%`） | $MN$（`32 MB`）远大于 $MK, KN$（`8 MB`），中间倒腾 4 次高达 **`128 MB`**，融合收益极高 |
| **Decode 单 Token (`M=1`)** | `M=1, K=4096, N=4096` | `32.047 MB` | `32.016 MB` | **`1.001×`**（省 `< 0.1%`） | **极度 Memory-bound，99.9% 带宽被权重 `W (32 MB)` 淹没**！此时融合省的不是 HBM 字节，而是 **2 次 Kernel Launch CPU 发射延迟（~10–30 μs）** |
| **纯逐点链 `Bias + ReLU`**<br>*(如 `cuBLAS` 后接 Epilogue 拆开融)* | `M=1024, N=1024`（无 `W`） | `8.00 MB` | `4.00 MB` | **`2.00×`**（砍半 `50%`） | 无大权重遮挡，每多融 1 个逐点算子就能直接省掉 1 写 1 读（`2MN·B`） |

### 3.4 2 个工程上“不应融合（越融越慢）”的负优化反例

1. **反例 1｜Register Spill 激增 / 片上 SRAM（SMEM / UB）爆容 → Occupancy 断崖下跌**
   - **触发机制（直连 Day 3）**：把过多算子或状态庞大的算子（多路归约、大 Tile、复杂非线性）强行塞进单个 Kernel，单线程同时活跃（`Live`）的寄存器数超出硬件上限（如 GPU 单线程 `255` 寄存器 / `--maxrregcount`）或昇腾 NPU 片上 UB 容量。
   - **后果**：编译器要么触发 **Register Spill**（生成 `LDL`/`STL` 把溢出变量读写到 Local Memory/HBM，本来想省 HBM 反倒凭空造出高频 HBM 访存！），要么为了不 Spill 强行压低 SM 并发 Warp 数（Occupancy 腰斩，藏不住访存延迟），性能直接负优化。
2. **反例 2｜破坏 `cuBLAS` / `cuDNN` / 昇腾 `ACLNN` 等厂商极致调优库**
   - **触发机制（直连 Part 1 L3）**：在大规模 Compute-bound 矩阵乘（如 `M=N=K=4096` 的 `MatMul + ReLU`）场景，若为了省掉尾部轻量 `ReLU` 的几 MB HBM 访存，把 `MatMul` 强行从 **cuBLAS（手写 SASS 汇编 + Tensor Core 极致双缓冲流水）** 拆出来，交给通用编译器自动生成融合 TensorIR Kernel。
   - **后果**：尾部 `ReLU` 原本只占总耗时的 1%–3%，但自生成 GEMM 的 Tensor Core 利用率可能从 85% 跌到 40%，**捡了芝麻丢了西瓜**。
   - **工业正道**：① 优先复用厂商库原生支持的 **Epilogue 融合接口**（如 `cuBLASLt` 原生 `GEMM + Bias + ReLU/GELU`）；② 把编译器自动融合集中在 **Memory-bound 算子链**（如 `Bias + ReLU + Residual`、`RMSNorm + Residual`）或厂商库未覆盖的长尾/小 Shape 算子。

---

## 4. 常见困惑与硬件直觉纠偏（`/btw` 深度问答实录）

> 记录学习 Part 1 & Part 3 时亲历的 4 个高频深层卡点与 C/CUDA 视角纠偏，防止日后复习或面试时再次踩坑。

### Q1｜HBM 和“算子融合”到底有什么硬件因果关系？
- **硬件分层直觉**：**HBM** = GPU 的 Global Memory（对应华为昇腾 **GM**、CPU 主存 **DRAM**），容量大但延迟高、带宽贵；片上 **Register / SMEM（或昇腾 UB）** 带宽比 HBM 快几十到上百倍。
- **核心硬件铁律**：一个独立 CUDA Kernel 执行退出后，它占用的**寄存器和 SMEM 会立刻清空销毁**。数据如果想传给下一个独立 Kernel，唯一的通路就是 **“先写回 HBM，下个 Kernel 再从 HBM 读出来”**。
- **因果闭环**：`Linear → Bias → ReLU` 若拆成 3 个独立 Kernel，中间草稿 `Y1`、`Y2` 就被迫白白往返 HBM **4 趟**（写 `Y1` → 读 `Y1` → 写 `Y2` → 读 `Y2`）；完全融合进 1 个 Kernel 后，`Y1`/`Y2` 全程留在片上寄存器里接力算完，彻底消灭这 4 趟 HBM 流量。

### Q2｜图级融合都已经合成 1 个函数了，为什么还要循环级融合？（3 阶段 C/CUDA 代码对照）
看下面 3 种状态的伪 C/CUDA 代码，一眼看穿两者的接力关系：

```c
// 【状态 0：未融合】3 个独立 Kernel，3 次 Launch，Y1 / Y2 全部落盘 HBM
matmul_kernel(X, W, Y1);   // 写 2 MB Y1 到 HBM
bias_kernel(Y1, b, Y2);    // 从 HBM 读 2 MB Y1，写 2 MB Y2 到 HBM
relu_kernel(Y2, C);        // 从 HBM 读 2 MB Y2，写 2 MB C 到 HBM

// 【状态 1：仅做图级融合（Relax FuseOps + FuseTIR）】
//   进了同一个 Kernel 房间（省了 2 次 Launch），但 3 段 for 循环仍上下并列排排坐！
//   必须先算完整张 2 MB 的 Y1 才轮到循环 2 —— 寄存器装不下 2 MB，Y1/Y2 照样落盘 HBM，显存流量 1 字节没省！
void fused_kernel_after_graph_fusion_only(X, W, b, C) {
    float Y1[1024][1024], Y2[1024][1024];       // 太大，只能放 HBM
    for (i...) for (j...) for (k...) Y1[i][j] += X[i][k] * W[k][j];
    for (i...) for (j...)            Y2[i][j]  = Y1[i][j] + b[j];
    for (i...) for (j...)            C[i][j]   = max(Y2[i][j], 0);
}

// 【状态 2：再做循环级融合（TensorIR split + reorder + reverse_compute_at）】
//   进房间后真正流水线接力：Bias/ReLU 钻进 MatMul 内层小块（如 8 个 float），
//   Y1/Y2 压成极小寄存器数组，算完只把最终 C 写回 HBM 一次 —— 这才真正消灭 4 趟 HBM 流量！
void fused_kernel_after_loop_fusion(X, W, b, C) {
    for (i = 0; i < 1024; i++) {
        for (j0 = 0; j0 < 128; j0++) {
            float y_reg[8] = {0};               // 对应 Part 2 压缩出的 Y(1, 8) = 32 B，驻留寄存器！
            for (k = 0; k < 1024; k++)
                for (j1 = 0; j1 < 8; j1++)
                    y_reg[j1] += X[i][k] * W[k][j0*8 + j1];
            for (j1 = 0; j1 < 8; j1++) {        // 趁热在寄存器里接力算完 Bias + ReLU
                float y2 = y_reg[j1] + b[j0*8 + j1];
                C[i][j0*8 + j1] = max(y2, 0.0f);// 全程唯一一次写回 HBM！
            }
        }
    }
}
```

### Q3｜层级高低与职责归属纠偏（高价值易错点！）
- **常见误区**：误把“循环级融合”当成更高层，或误以为“循环级融合只归手写算子工程师、图级融合才归编译器”。
- **准确认知**：
  1. **层级高低**：越宏观越抽象 = 层级越高；越贴近循环与寄存器 = 层级越低。因此 **L1 图级融合是更高层（宏观全图拓扑分堆）**，**L2 循环级融合是更底层（微观循环分块与寄存器接力）**。
  2. **职责归属**：在现代 AI 编译器中，**L1 图级融合（Relax / `torch.fx` / MLIR `TOP`）与 L2 循环级融合（TensorIR / Triton / MLIR `Affine`·`Linalg`）全都是编译器自动完成的前后两道工序**；Part 2 手动敲 Schedule 只是为了解剖编译器下层原理。

### Q4｜L2 循环级优化与“算子优化工程师”的边界，以及个人项目定位
- **物理本质完全相同，区别在「手工精雕」vs「自动化工厂」**：AI 编译器下层（L2）本质上就是 **把算子优化（Tiling / Fusion / 寄存器复用 / Double Buffer）自动化与批量化**。
- **工业大厂真实分工（呼应反例 2 不破坏 cuBLAS）**：
  - **头部 5% 核心重算子**（大 GEMM、FlashAttention 等占 80% 算力）→ 算子工程师手写汇编级极限优化，沉淀为 **L3 算子库**（cuBLAS / CANN ACLNN）；
  - **长尾 95% 算子 & 千变万化的融合组合 / 动态 Shape / 跨芯片迁移** → 组合爆炸人手写不过来，交给 **AI 编译器（L1 图级 + L2 循环级）** 自动批量生成。
- **复合能力优势（直连后续 8 周路线）**：亲手写过 CUDA / Ascend C、踩过 Register Spill、UB `32B` 对齐和 Double Buffer 硬件坑的人做 AI 编译器最吃香，写出的编译 Pass 不会纸上谈兵——这正对应后续三大硬产出：**W2（Triton+CUDA 接入 Qwen2.5 端到端）→ W3–W5（把 Ascend C 硬件约束沉淀为 `mini-llm-mlir-pass`）→ W6（剖析 `tpu-mlir` `TOP` + `LayerGroup`）**。

### Q5｜Part 1 易混点速查备忘
- **传统 LLVM vs AI 编译器锚定**：传统编译器（Day 1–3）直接在标量/一维数组上做 CFG/SSA/循环优化；AI 编译器在 LLVM 之上多了 **L1 计算图（Relax）+ L2 多维张量循环（TensorIR）** 两层高层语义，最终仍 Lower 到 LLVM / PTX / NPU 后端。
- **ONNX 定位**：ONNX 只是跨框架通用的**计算图图纸**（静态交换格式），既不是编译器也不是可执行机器码。
- **大 $K$ 并行辨析**：CUDA 1D/2D Blocktiling 切的是空间轴 `M, N`（解决输出并行与缓存复用），**不能**解大 $K$ 小 $M,N$ 并行度不足；大 $K$ 并行必须用 **Split-K（TensorIR `rfactor`）**（分段私有累加 + 二次归约）。

---

## 5. W1-Day 7 周拷闭卷验收清单（待补考）

> 本次实验代码、定量算账与深度答疑已全部完成，以下 **3 道 Day 4 硬指标闭卷口述题** 统一并入 **W1-Day 7 周拷** 现场闭卷作答：

- [ ] **闭卷题 ①**：`T.axis.reduce` 为何不能像 `T.axis.spatial` 那样直接无锁并行？若业务遇大 $K$ 小 $M,N$ 必须在 $K$ 维提并行度，工程如何解（Split-K / `rfactor` 两阶段思路）？
- [ ] **闭卷题 ②**：`reverse_compute_at` 具体如何消除中间 Buffer `Y` 写回主存（结合循环位置变化 + `PlanAndUpdateBufferAllocationLocation` / `CompactBufferAllocation` 缓冲压缩）？
- [ ] **闭卷题 ③**：图级融合（Relax）vs 循环级融合（TensorIR）的分工边界是什么？并脱稿讲清 **2 个不应融合的工程反例**（Register Spill / 破坏 cuBLAS 等调优库）。
