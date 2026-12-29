# 循环变换、依赖合法性与寄存器分配笔记（W1-Day 3）

> **衔接前置**：默认已掌握 Day 1（CFG / SSA / `φ` / Out-of-SSA）与 Day 2（[`p5.md`](p5.md) 数据流 / Liveness / UB 复用 4 条件、[`p7.md`](p7.md) `Dom` / `DF` / LICM）。本篇跳过 Polyhedral 数学推导与图着色源码，只抓**硬件直觉、合法性安检门与工程权衡**，反向映射至本地 `cuda-kernels-opt`（SGEMM / RMSNorm）与 Ascend C Double Buffer 实践。
>
> **核心收口（Day 3 闭环）**：
> 1. **循环变换 4 件套**（Tiling / Unroll / Fusion / Double Buffer）在 **片上容量 × 并发度（Occupancy）× 访存带宽** 三角板上做交易，开了不一定快；
> 2. **依赖合法性**是所有循环变换的安检门：标量靠 SSA 消掉假依赖，数组/指针靠 **RAW / WAR / WAW + 循环携带依赖 + `__restrict__` 无别名** 判定；
> 3. **寄存器分配**接续 `p5.md` 的 `Liveness` → 干涉图 → 图着色 / 线性扫描 → **GPU Register Spill（`LDL`/`STL`）vs Occupancy 权衡**。

---

## 1. 循环变换 4 件套（硬件直觉与负优化边界）

| 变换 | 人话本质（硬件在干嘛） | 锚定本地代码 / 经验 | 翻车 / 负优化边界 |
| :--- | :--- | :--- | :--- |
| **Loop Tiling（分块）** | 把一遍遍冲穿 HBM/DRAM 的大循环切进能塞下 **SMEM / UB / L1 / 寄存器** 的小块反复复用，抬高算术密度 | `sgemm_v2_smem_kernel` 切 `32×32` 进 SMEM（DRAM 降约 `32×`）；下一步 V3/V4 的 2D Blocktiling + 寄存器分块再切一层进 Register File | ① Tile 太大 → SMEM/UB OOM 或压低 Occupancy；② Tile 太小 → 地址计算/搬运/同步开销反客为主；③ 非整除脏 Shape → 分支与 padding 开销（`row < M && a_col < K`） |
| **Unroll（展开）** | 复制循环体 N 份：砍掉分支/递增指令开销、暴露 ILP，**并把循环下标变成编译期常量** | `sgemm_v2` 的 K 维 `#pragma unroll`；`rmsnorm_kernels.cuh` 展开 `Pack<T, P>` 小循环，确保 `buf[i]` 进**寄存器**而非 Local Memory | ① 代码膨胀（I-Cache Miss）；② 活跃变量重叠暴涨 → 寄存器压力激增甚至 Spill；③ trip count 过大或未知时强行 full unroll 会拖爆编译时间 |
| **Fusion（融合）** | 合并遍历同一份数据的多段循环，让中间结果留在**寄存器**，省掉 HBM 往返读写与多余 Kernel Launch | `rmsnorm` 中 `AffineStore` 已融合 `norm * gamma`；可扩展 `DirectLoad` 并入 `residual + x` 实现 RMSNorm+Residual 融合 | ① 多消费者/中间结果需外部观测 → 省不掉写回或被迫重算；② 归约维度不匹配（需先整行 reduce 得 `inv_rms`，必须经 `__syncthreads()` 隔开）；③ 寄存器叠加爆表 Spill，或拆散 cuBLAS 等高优库算子 |
| **Software Pipelining / Double Buffer（软件流水 / 双缓冲）** | 把“第 `t+1` 块搬运”与“第 `t` 块计算”重叠，用 **2× 片上缓冲 + Prologue/Epilogue** 隐藏访存延迟 | **Ascend C UB Double Buffer**（MTE2 搬运与 Vector/Cube 计算乒乓重叠）；CUDA Ampere+ 对应 `cp.async` 多级流水 | ① 2× 片上空间直接导致 UB/SMEM OOM 或 Occupancy 腰斩；② 计算过轻（严重 Memory-bound）或迭代次数太少 → 延迟藏不住，白付填/排空与同步开销 |

> **关键认知（反直觉铁证，源自 `cuda-kernels-opt` RTX 4060 实测）**：
> 手写 SMEM Tiling/缓存未必赢过硬件自动缓存。在 RMSNorm `cols = 8192`（并发工作集仅 `3 MB` FP32 / `1.5 MB` FP16，远小于 RTX 4060 的 `24 MB` L2 Cache）时，**不缓存、两遍读的 `rms_block_v2_2`（`226.68 GB/s`）反杀 0 Bank Conflict 的 SMEM 版 `v1_3`（`221.28 GB/s`）**——因为 `v2_2` 几乎零 SMEM、Occupancy 拉满、指令更少且第二遍命中 L1/L2；直到 `cols = 65536` 工作集达 `24 MB` 撑爆 L2，有效带宽才跌至 **`168.37 GB/s`**（吻合理论两读一写上限 `256 × 2/3 ≈ 170.7 GB/s`）。

---

## 2. 《手写算子 vs 编译器自动 Pass 对照表》（4 列 × 6 项）

| 我的做法（CUDA / Ascend C） | 编译器对应 Pass | 合法性前提 | 翻车 / 负优化边界 |
| :--- | :--- | :--- | :--- |
| **2D Blocktiling**（`sgemm` V4 规划：线程算 `TM×TN` 输出子块，外积复用 SMEM） | **Loop Tiling / Affine Loop Tiling**（`mlir-affine-loop-tile` / TensorIR `split` + `reorder`） | ① 循环边界/下标可分析；② 存在可合法交换的内外层循环（依赖向量无“一正一负”）；③ 归约维度满足结合律（注意 FP 累加顺序微差） | Tile 选太大 → SMEM 爆量压低 Occupancy、寄存器爆表 Spill；Tile 太小 → 访存复用率低且地址算术占主导；脏 Shape（非整除）产生大量尾块分支与浪费 |
| **`float4` 向量化**（`rmsnorm_kernels.cuh` 的 `Pack<T, P>` 128-bit 读写） | **Loop Vectorization / SLP Vectorization**（LLVM `LoopVectorize` / TensorIR `vectorize`） | ① 相邻迭代间**内存连续（unit-stride）**；② 指针无别名（`__restrict__`）且无跨迭代 RAW/有害 WAR；③ 起始地址与元素数满足对齐（如 `16B` 对齐或具备尾块 peel/scalar fallback） | ① 非对齐地址强转触发 misaligned fault 或性能悬崖；② 跨步访问（strided）反倒拆碎向量；③ 存在尾块未处理越界；④ 打包/解包指令过多导致低收益（尤其 FP16 `PACK=8` 寄存器与类型转换膨胀） |
| **RMSNorm + Residual 融合**（`rmsnorm` 规划扩展：`Load` 并入 `x + r`、`AffineStore` 融合 `* gamma`） | **Operator / Loop Fusion**（图级 Relax/Linalg Fusion + 循环级 `compute_at` / `LoopFuse`） | ① 生产者与消费者无 **fusion-preventing 跨迭代依赖**（如 `L2(i)` 不得读 `L1(i+d)`）；② 迭代域/归约边界一致（逐元素可融，全行 reduce 前后须有同步屏障）；③ 中间张量无外部多消费者或仍需按语义写回（否则省不到 HBM） | ① 融合后活跃变量叠加引发 **Register Spill**（`LDL`/`STL`）；② 若强行移位融合摧毁了原本各自独立的并行度，GPU 上反而更慢；③ 拆散 cuBLAS/高优手调库算子；④ 残差输出若外部仍需保留（常见 pre-norm LLM），写回流量只能省读不能省写 |
| **Double Buffer（双缓冲）**（Ascend C UB 乒乓流水 / `sgemm` V6 `cp.async` 规划） | **Software Pipelining / Multi-buffering**（LLVM `MachinePipeliner` / MLIR `scf-pipelining` / Triton `num_stages`） | ① 片上空间装得下 **2×（或 `N` 级）缓冲**且满足对齐（如 Ascend C UB `32B` 对齐）；② 异步拷贝与计算之间必须配齐同步屏障（`EnQue`/`DeQue`、`SetFlag`/`WaitFlag` 或 `cp.async.wait_group`），杜绝 WAR 覆盖；③ 明确拆分 Prologue / 主循环 / Epilogue 边界 | ① 片上空间翻倍导致 **UB/SMEM OOM** 或 SM 并发 Block 减半（Occupancy 腰斩）；② 迭代次数太少（`num_tiles` 仅 1~2）白付 Prologue/Epilogue；③ 严重 Memory-bound、算力极轻时搬运延迟根本盖不住 |
| **`#pragma unroll`**（`sgemm_v2` 的 K 维、`rmsnorm` 中 `Pack` 与 `warp_reduce` 循环） | **Loop Unrolling**（LLVM `LoopUnroll` / `FullUnroll` / Jam） | ① trip count 编译期已知（或可安全做剩余循环 Remainder/Epilogue）；② 若含局部数组（如 `float buf[P]`），展开后下标须能折叠为常量，才能触发 **SROA / 进寄存器**；③ 不改变循环携带依赖顺序 | ① **代码膨胀**导致 I-Cache Miss；② 多轮指令重叠使**活跃区间变长 → 寄存器暴涨 / Spill**；③ `Unroll` 系数过大在未知/动态大循环上拖爆编译时间与寄存器文件 |
| **寄存器分块（Register Tiling）**（`sgemm` V3/V4 规划 + `rmsnorm` Tier 1 `float buf[COLS_PER_THREAD]`） | **Register Tiling + Scalar Replacement (SROA / Mem2Reg)**（配合后端 RegAlloc） | ① 分块大小编译期确定且数组无动态下标/不取地址逃逸，编译器才能将数组元素拆进虚拟寄存器；② 跨迭代/线程读写无冲突别名（私有多累加器或归约合法）；③ 总寄存器数在硬件阈值内 | **典型双刃剑**：`rms_warp_v2` 在 `cols <= 1024`（每线程 32 float）跑出 **`231.70 GB/s`（90.5%）**；一旦强推至 `cols = 8192`（光 `buf` 就要 256 regs/thread），直接**爆寄存器 Spill（`LDL`/`STL`）+ Occupancy 归零**，性能瞬间崩盘 |

> *注：表中 `sgemm` V3/V4/V6 与 `RMSNorm+Residual` 为 `cuda-kernels-opt` 仓库中已规划/待合入的下一步版本，`sgemm_v2`、`rmsnorm` 三档模板与实测数据均来自仓库当前代码与基准测试。*

---

## 3. 数据依赖合法性（循环变换的安检门）

### 3.1 三类数据依赖

| 类型 | 全称 | 先后关系 | 真/假 | 能否靠重命名 / 加缓冲消除？ |
| :--- | :--- | :--- | :---: | :--- |
| **RAW** | Read After Write（真依赖 / Flow） | 先写，后读 | **真依赖** | **不能**（数据真的流过去了；要并行通常只能换算法如 Scan，或加同步按序走） |
| **WAR** | Write After Read（反依赖 / Anti） | 先读，后写 | **假依赖** | **能**（只是复用同一地址；靠 out-of-place 新建数组、快照缓冲或 Double Buffer 消除） |
| **WAW** | Write After Write（输出依赖 / Output） | 先写，后写 | **假依赖** | **能**（靠重命名/私有化消除；但乱序并发写同一地址会写坏最终结果） |

- **衔接 Day 1 SSA**：标量世界转 SSA 后每个变量只写一次，**WAR / WAW 自动消失**，只剩真依赖 RAW；但数组与指针存在下标计算和**别名（Aliasing）**，SSA 管不住内存地址重叠，所以必须做数组级依赖分析，并且源码挂 **`__restrict__`**（同 `p7.md` LICM 不变式外提的前提）才能向编译器承诺“不重叠”。
- **迭代内 vs 循环携带（Loop-carried）**：
  - 同一轮 `i` 内读写同下标 → 不同 `i` 互相独立 → 可并行 / 向量化；
  - 第 `i` 轮与第 `i + d` 轮（`d > 0`）访问同一内存单元 → **循环携带依赖，依赖距离 = `d`**（注意：第 `i` 轮读“未来下标” `a[i+1]`、第 `i+1` 轮写 `a[i+1]`，就是跨迭代 **WAR**）。

### 3.2 三条“红灯禁令”（面试高频）

1. **禁止直接并行为 SIMD / `float4` / 多线程 `parallel`**：
   - 存在跨迭代 **RAW**（非可结合规约如 `sum += x`）；
   - 未做重命名/缓冲就原地并行跨迭代 **WAR / WAW**；
   - 存在未排除的指针别名（缺 `__restrict__`）或非连续/非对齐访存。
2. **禁止直接 Fusion（合并两循环 `L1`、`L2`）**：
   - 原执行序：`L1` 全部跑完 → `L2` 全部跑完；直接融合后：每轮 `i` 紧接着跑 `S1(i); S2(i)`。
   - **Fusion-preventing 铁律**：只要融合颠倒了原本的跨迭代先后序——最典型是 **`L2(i)` 读到了 `L1(i + d)`（`d > 0`，未来轮次）才写的值**——直接融合必错！
   - *最稳排查法*：把前 3 轮展开，分别写出“原顺序”与“融合后顺序”对同一元素的读写时间线。
3. **禁止 Loop Interchange（交换内外层循环 `i, j`）**：
   - 依赖距离向量 `(di, dj)` 出现 **“一正一负”**（如 `(1, -1)`）：原 `(i, j)` 按字典序 `di = +1 > 0` 合法；交换成 `(j, i)` 后第一维变成 `dj = -1 < 0`，依赖倒置，严禁交换！全部 `≥ 0` 时可安全交换。

---

## 4. 三道循环依赖判题全复盘

> 统一假设：不同数组指针互不重叠（`__restrict__`）。

### 题 1：跨迭代 RAW
```c
for (int i = 1; i < N; ++i) {
    a[i] = a[i - 1] + b[i];
}
```
- **标准答案**：① 跨迭代（循环携带）**RAW**，依赖距离 `1`（第 `i` 轮写 `a[i]`，第 `i+1` 轮读 `a[i]`）；② **不能**直接 `SIMD / float4` 或多线程无锁并行（真依赖无法靠重命名/加缓冲破解）。
- **批改状态**：✅ **全对**（手写展开 `a[2]` → `a[3]` 链路清晰，准确区分 RAW vs WAR）。
- **面试加分点**：该式即前缀和（Prefix Sum / Scan），并行化唯一出路是**换算法**（`Blelloch` / `Hillis-Steele` 并行 Scan，GPU 上配合 Warp Shuffle `__shfl_up_sync` 分层扫）。

### 题 2：跨迭代 WAR
```c
for (int i = 0; i < N - 1; ++i) {
    a[i] = a[i + 1] + c[i];
}
```
- **标准答案**：① 跨迭代 **WAR**，依赖距离 `1`（第 `i` 轮先读旧 `a[i+1]`，第 `i+1` 轮再覆写 `a[i+1]`）；② **不能原地直接多线程并行**（线程 `i+1` 可能提前覆盖 `a[i+1]`，导致线程 `i` 读到新值算错）；最小化解改动是 **out-of-place 新建输出数组** `out[i] = a[i + 1] + c[i]`（或先全量读进寄存器/SMEM 快照，同步后统一写回），消除假依赖后即可安全并行。
- **批改状态**：⚠️ **8.5/10**（依赖与化解方案均正确；**注意面试表达要先把“原地直接并行 = 不行”拍死**，再接“新建数组化解”）。

### 题 3：双循环 Fusion 合法性与并行性
```c
// L1
for (int i = 1; i < N - 1; ++i) a[i] = b[i] * 2.0f;
// L2
for (int i = 1; i < N - 1; ++i) d[i] = a[i + 1] + a[i - 1];
```
- **标准答案**：
  1. **两条跨迭代 RAW**：
     - **正向 RAW（安全）**：`L1(i)` 写 `a[i]` → `L2(i+1)` 读 `a[(i+1)-1] = a[i]`（融合后顺序不变）；
     - **反向 RAW（阻止直接融合 / fusion-preventing）**：`L1(i+1)` 写 `a[i+1]` → `L2(i)` 读 `a[i+1]`（融合后 `L2(i)` 跑到 `L1(i+1)` 前面）。
  2. **直接融合 = ❌ 不合法**（第 `i = 1` 轮 `d[1] = a[2] + a[0]` 会读到尚未被 `L1(2)` 写入的旧 `a[2]`）。
  3. **进阶改写（`Loop Shifting` + Prologue / Epilogue，保住合法融合）**：
     ```c
     // Prologue：原 L1(1) 提前，供后续 d[2] 使用（a[0] 为原数组保留边界）
     if (N > 2) a[1] = b[1] * 2.0f;

     // 主循环：只跑到 N - 2（若跑到 N - 1 会越界覆写原数组保留的 a[N-1]！）
     for (int i = 1; i < N - 2; ++i) {
         a[i + 1] = b[i + 1] * 2.0f;
         d[i] = a[i - 1] + a[i + 1];
     }

     // Epilogue：单独算最后一轮 d[N - 2]，不写入 a[N - 1]
     if (N > 2) d[N - 2] = a[N - 3] + a[N - 1];
     ```
     *（`N = 3` 边界自检：Prologue 写 `a[1]` → 主循环 0 次 → Epilogue 算 `d[1] = a[0] + a[2]`，与原双循环完全一致。）*
  4. **融合后还能并行吗？（工程权衡！）**：
     - 靠 `a[]` 传值的移位融合版**不能直接并行**（`i` 轮写 `a[i+1]`，`i+2` 轮读 `a[i+1]`，仍有跨迭代 RAW）——**反例提醒**：如果 Fusion 反而摧毁并行度，GPU 上宁可拆成两个全并行循环！
     - 想**既融合又 100% 并行**：直接**前向替换/重算** `d[i] = b[i+1]*2.0f + b[i-1]*2.0f`（若外部还要 `a[]`，顺手多写一句 `a[i] = b[i]*2.0f`）——即 Halide / Triton 常用的**“冗余计算换融合与并行”**。
- **批改状态**：🔥 **8/10**（自发想到 `Loop Shifting` 把 `L1` 第一轮放外面，直觉极强！修正 3 点：① 小笔误 `b[1]` 实为 `d[1]` 且循环从 `1` 起不含写 `a[0]`；② 明确答出“直接融合 = 不合法”；③ 补齐头 `a[1]` Prologue 与尾 `a[N-1]` 不越界 Epilogue）。

---

## 5. 寄存器分配 → GPU Spill 与 Occupancy 权衡

### 5.1 完整流水线（无缝衔接 `p5.md` Liveness）

```text
Liveness（p5.md 后向分析，得出每个程序点的 Live 集合）
   │  在同一程序点同时 Live 的两个虚拟寄存器 = 生命周期重叠，不能共用物理寄存器
   ▼
干涉图（Interference Graph）
   │  节点 = 虚拟寄存器/变量；边 = 同时活跃（互相干涉）
   ▼
物理寄存器分配（二选一）
   ├─ 图着色（Graph Coloring，LLVM Greedy / NVPTX 等 AOT 后端常用）：
   │    用 K 种颜色染色使相邻节点异色。
   │    Simplify：度 < K 的节点先压栈（必有空色）；
   │    Potential Spill：全 ≥ K 时选“溢出代价最低”（循环外/少用）先押后；
   │    Select：弹栈着色，真无色则 Actual Spill → 插 load/store → 重跑 Liveness。
   │    特点：质量高，但建干涉图开销较大。
   └─ 线性扫描（Linear Scan，JIT / 强调编译速度常用）：
        不建完整干涉图，将生命周期压成 [start, end] 区间按起点排序扫一遍，
        同时活跃数 > K 时直接踢掉结束最晚（或代价最低）的去 Spill。
        特点：O(N log N) 极快，但对“中间有空洞”的生命周期复用不如精细分配器。
```

### 5.2 GPU 核心差异：寄存器是“SM 共享池”而非固定单核预算

CPU 单核物理寄存器数是死的（超了才 Spill）；GPU 每个 SM 的 Register File 是一整块共享池（单线程硬顶上限 `255` 个 32-bit 寄存器），**同时分给所有驻留 Warp**：

$$\text{SM 可驻留线程数（受寄存器约束）} \approx \frac{\text{SM 总寄存器数}}{\text{每线程寄存器数}}$$

*（最终 Occupancy 取 **寄存器约束 / SMEM 容量约束 / Max Blocks per SM** 三者的最小值。）*

**经典 4× 反比对比（摘自你手写笔记）**：

| 策略 | 寄存器 / 线程 | SM 可驻留线程（以 64K 池示意） | 特点与风险 |
| :--- | :---: | :---: | :--- |
| **节俭型** | `32` | `2048`（拉满） | Warp 多、延迟隐藏强；但压过头（如强加 `--maxrregcount`）会触发 **Register Spill** |
| **寄存器多** | `128` | `512`（砍至 `1/4`） | 零 Spill、单线程 ILP 高；但 **Warp 少了，切换有限，可能掩盖不了访存延迟** |

### 5.3 Register Spill 真相与实战证据

- **什么是 Spill**：寄存器不够放活跃变量，编译器把多余变量溢出到 **Local Memory**。注意 Local Memory 是个骗人的名字——它只是**线程私有逻辑空间，物理上位于 DRAM（可蹭 L1/L2）**！一旦溢出，PTX/SASS 中立刻出现 **`LDL` / `STL`** 指令，延迟与 MIO 流量瞬间恶化（可用 `nvcc -Xptxas=-v` 或 `cuobjdump` / `ncu` 排查）。
- **什么时候“少 Warp + 多寄存器”反而赢？**
  - **Compute-bound 大 Tile GEMM**：只要剩下 Warp 还够遮盖流水线延迟，零 Spill + 高 ILP（外积寄存器复用）通常优于硬压寄存器换 Occupancy；
  - **Memory-bound / Latency-bound 算子（如大 `cols` RMSNorm）**：需要足够多 Warp 藏延迟，寄存器爆表或 SMEM 挤占直接崩盘。
- **锚定本地 `rmsnorm` 实测边界（RTX 4060 `sm_89` vs A100 `sm_80`）**：
  - `cols = 1024`：`rms_warp_v2` 每线程 `32` 个 float 放进寄存器 `buf[]`，零 SMEM、一次 Global Load → **`231.70 GB/s`（90.5% 理论峰值）**。
  - `cols = 8192`：不能再硬塞寄存器（光 `buf` 就要 256 regs/thread 必 Spill），切换 Block 级；且 RTX 4060 拥有 `24 MB / 24 SM = 1024 KB/SM` 大 L2，使 0 大 SMEM、高 Occupancy 的 `v2_2`（`226.68 GB/s`）反杀 `v1_3`（`221.28 GB/s`）。
  - `cols = 65536`：并发工作集 `96 × 256 KB = 24 MB` 撑爆 L2，有效带宽精准跌至 **`168.37 GB/s`**（两读一写上限 `256 × 2/3 ≈ 170.7 GB/s`）。
  - **跨架构警示**：A100 `L2 / SM = 40 MB / 108 SM ≈ 379 KB/SM`（不到 4060 的 40%），但 SMEM 高达 `164 KB/SM`，因此工业级调度必须按 `ActiveBlocks × RowBytes vs L2Size` 动态选 Tier，不能写死 `cols` 阈值。

---

## 6. 侧边 `/btw` 追问精编（11 问全收录，面试避坑版）

### 6.1 硬件存储层级与 GPU vs 昇腾 NPU 访存模型（Q1–Q4）

- **Q1｜术语分家**：HBM/DRAM 是片外慢内存；`SMEM` 是 **GPU 专属**；`UB` 是 **华为昇腾 NPU 专属**；`L1` / 寄存器通用（GPU 上 L1 与 SMEM 常共用物理 SRAM）。**“冲穿”** = 数据超片上容量被反复挤出、被迫回 HBM 重读。
- **Q2｜NPU 的 UB 是什么**：**Unified Buffer**，昇腾 DaVinci 架构 AI Core 内片上高速 SRAM（常见 `192–256 KB`），是软件显式管理的 Vector 专用工作台（`CopyIn → Compute → CopyOut`），串联 Tiling、Liveness 复用和 Double Buffer。
- **Q3 & Q4｜GPU vs NPU 访存模型对照（“厨房备菜台”直觉）**：

| 维度 | NVIDIA GPU | 华为昇腾 NPU（DaVinci） |
| :--- | :--- | :--- |
| **算力单元操作数** | 同样**只能算寄存器**（所谓“直读显存”实际是硬件隐式 `HBM → L2 → L1 → Reg`） | 显式搬到片上 Buffer 再送计算单元（另配 L2 Cache） |
| **通路分工** | 统一走 L1/L2/SMEM + Reg | 按单元分 3 条显式通路：**Vector**（`GM ↔ UB ↔ Vector`）、**Cube**（`GM → L1 → L0A/L0B → Cube → L0C → GM`）、**Scalar**（标量寄存器，`GetValue`/`SetValue` 读 GM 极慢） |
| **隐藏延迟手段** | **自动跑腿 + 多开桌切 Warp**（靠大量驻留 Warp 切换遮盖延迟） | **显式备菜台 + DMA + Double Buffer**（Ping/Pong 流水重叠代替 Warp 切换） |
| **以 4 MB `c[i]=a[i]+b[i]` 为例** | 线程直接发起访存，硬件管缓存、SM 轮流切 Warp | 软件按 Tile 用 DMA 搬进 UB → Vector 算 → 搬回 GM，两份 UB 交替流水 |

### 6.2 片上 OOM 算账 & `Unroll` 常见误解（Q5–Q6）

- **Q5｜OOM（Out Of Memory）= 片上小缓存爆了**（直接对应 **W5 MLIR Pass** 自动缩 Tile / 降级单缓冲）：
  - **GPU 例**：`sgemm_v2` 若取 `BLOCK_SIZE = 128` → `2 × 128 × 128 × 4B = 128 KB > 48 KB`（静态 SMEM 默认上限），编译/启动直接超限。
  - **昇腾例**：`256 KB` UB 开 Double Buffer（`a, b, c` 3 张表 × 双缓冲 × `64 KB`）→ `6 × 64 KB = 384 KB > 256 KB`，必须缩小 Tile 或降级单缓冲。
- **Q6｜纠偏：`#pragma unroll` ≠ 把大数组放进寄存器！**
  - `Unroll` 本身只是把循环体复制展开（去分支/递增 + 暴露 ILP）；大数组依然在显存里。
  - **进寄存器是副作用**：`rmsnorm_kernels.cuh` 里展开后 `buf[i]` 下标变成**编译期常量**，编译器才敢把元素拆进寄存器（否则动态下标可能被迫落 Local Memory）。
  - **负作用**：展开过猛会让多个 load 提前并发、活跃变量重叠 → 寄存器压力暴涨 / Spill + 代码膨胀。

### 6.3 依赖分析降维展开与“依赖距离”公式（Q7、Q11）

- **Q7｜手推 `i = 0, 1, 2` 吃透模块 2**（用非判题原式辅助记忆）：
  - 无跨迭代：`y[i] = x[i] * 2` → 任意并行；
  - 跨迭代 **RAW**：`x[i] = x[i-2] + 1`（`d = 2`，规约 `sum += ...` 是例外）；
  - 跨迭代 **WAR**：`p[i] = p[i+1] + 5`（第 `i` 轮先读旧 `p[i+1]`、第 `i+1` 轮再覆写 → 双数组 out-of-place 可破）；
  - **Aliasing 与 `__restrict__`**：无此承诺时编译器不敢假设指针不重叠；
  - **Fusion**：若 `L2(i)` 读 `t[i]` 可安全融；若读 `t[i+1]` 会提前读到未算出的垃圾值；
  - **2×2 格子看 Interchange**：`M[i][j] = M[i-1][j+1] + 1`，交换循环顺序后读到了未来才写的值。
- **Q11｜依赖距离 `d = 后发生迭代号 - 先发生迭代号`**：
  - **一维**：`d = 0` 任意并行；`d = 2`（如 `x[i] = x[i-2] + 1`）最多支持宽度 `≤ 2` 的向量化；`d = 1` 的 WAR（如 `p[i] = p[i+1] + 5`）原地并行有风险。
  - **二维距离向量**：`M[i][j] = M[i-1][j+1] + 1` 中，写 `(i-1, j+1)` → 读 `(i, j)`，距离向量 = `(1, -1)`；交换 `(i, j)` 为 `(j, i)` 后变成 **`(-1, 1)`**（首维变负），**严禁 Loop Interchange**。
  - **方向向量简记**：`(+)`（正向）、`(-)`（反向）、`0`（同轮）、`*`（未知/任意）。

### 6.4 `warp` 概念纠偏与 `K=2` 寄存器分配手算例（Q8–Q10）

- **Q8 & Q10｜纠偏拼写：`warp`（不是 `wrap`！）**，指 GPU 上 32 线程 SIMT 调度单位，SM 可做约 1 周期零开销 Warp 切换来隐藏约 400 周期访存延迟。**寄存器/线程与并发算账**：`65536 ÷ 32 = 2048` 线程（100%）vs `65536 ÷ 128 = 512` 线程（25%）；单线程超 `255` 上限直接 Spill（PTX `ld.local` / `st.local` → SASS `LDL` / `STL`）。**线程/Warp 太少的 3 点影响**：
  1. Warp 太少藏不住延迟，算力单元吹冷风；
  2. 单 Block 凑不满 32 线程（非 32 整数倍）会导致尾 Warp 空转浪费；
  3. **例外**：高 ILP（如 GEMM 寄存器分块 + 展开）下，低 Occupancy 也能靠单线程多条独立指令跑快。
- **Q9｜图着色 vs 线性扫描（`K = 2`，物理寄存器 `R0, R1`）**：
  - **例 1（无 Spill）**：干涉边 `a—b—c` + 孤立 `d`。
    - **图着色**：按度 `< 2` 依次摘除压栈 `d → a → c → b`；弹栈分配 `b→R0`、`c→R1`（避开 `b`）、`a→R1`（避开 `b`）、`d→R0`。
    - **线性扫描**：按 `[出生, 死亡]` 区间起点排序从头扫到尾，无需建完整干涉图。
  - **例 2（Spill 智商差距对比）**：三角形 `a—b—c`（全员度 `= 2 ≥ K`，`[3, 9]` 同时活跃），其中 `a: [1, 12]` **热循环读 50 次**、`b: [2, 9]` **冷门只读 1 次**、`c: [3, 10]` **热循环读 50 次**。
    - **朴素线性扫描**：按“结束最晚”踢掉 `a` → 热循环疯狂读写 Local Memory，性能血崩！
    - **图着色**：按**溢出代价（Spill Cost）**聪明踢掉冷门 `b` → 保住 `a, c` 常驻 `R0, R1`！

---

## 7. 闭卷验收自查清单（W1-Day 3）

- [x] 产出 `ir-foundations/loop-regalloc.md`，含 **4 列 × 6 项《手写算子 vs 编译器自动 Pass 对照表》**
- [x] 独立完成 3 道循环依赖判题（跨迭代 RAW / WAR / 双循环 Fusion），修正 Q2“原地不行”与 Q3“直接融合不合法 + `a[1]`/`a[N-1]` 边界”
- [x] 合并侧边 **`/btw` 全部 11 问精编**（含 GPU vs 昇腾 NPU 显式模型、OOM 算账、`Unroll` 纠偏、依赖距离向量、`warp` 拼写与 `K=2` 双例）
- [x] 闭卷 2 分钟脱稿串讲（手写通过核心框架，4 个面试加分细节见 §8.1）
- [ ] **延期至 W1-Day 7 周拷闭卷补考**：Day 1–3 【编译器快拷】4 题（题单与速记答案见 §8.2）
- [ ] `git commit` 并同步推送双远程 + 在总计划表补 W1-N3 三行复盘

---

## 8. 周拷待复习题单（串讲满分版 + Day 1–3 快拷 4 题）

### 8.1 闭卷串讲批改与 100 分口述模板

- **手写原稿已抓准**：变量多 vs 寄存器有限 → 干涉图 → 图着色 / 线性扫描 → GPU SM 寄存器池约束并发线程数 → `warp` 少藏不住搬运延迟 vs 多寄存器减少反复搬数据。
- **面试必须补齐的 4 个关键词**：
  1. **干涉图定义**：不是“变量是否联系”，而是 **在同一程序点是否同时活跃（`Live` 区间重叠）**；连边 = 绝不能共用同一物理寄存器。
  2. **图着色 vs 线性扫描**：**图着色**质量高、遇 Spill 按**溢出代价最低**踢冷变量（保热循环），但建图慢；**线性扫描**只按 `[start, end]` 区间扫一遍，`O(N log N)` 快但朴素策略常错踢长寿热变量。
  3. **Spill 精准触发条件**：单线程需要的活跃寄存器超过**单线程预算**（硬顶 `255` 个、或 `--maxrregcount` 限额 / 着色失败）→ 溢出到 **Local Memory（物理仍在 DRAM，可蹭 L1/L2）**，PTX/SASS 出现 **`ld.local`/`st.local` → `LDL`/`STL`**。
  4. **权衡落脚点**：**Compute-bound / 高 ILP**（如大 Tile GEMM）常宁可少 `warp` 保零 Spill；**Memory-bound / Latency-bound**（如大 `cols` RMSNorm）必须够多 `warp` 藏延迟。

> **2 分钟满分口述版**：
> 先用后向 `Liveness` 算出每个程序点的活跃变量集合；只要两个变量在同一点同时 `Live`，就在**干涉图**里连一条边表示不能共用物理寄存器。接着二选一分配：**图着色**（AOT 常用，用 `K` 色染色，缺色时按溢出代价踢冷门变量，质量高但慢）或 **线性扫描**（JIT 常用，按活跃区间排序扫一遍，快但复用与溢出选点更粗糙）。在 GPU 上，SM 的 Register File 是全体驻留线程**共享**的一块池子——如果单线程需要太多寄存器超过单线程上限（255 或 `--maxrregcount`），就触发 **Register Spill**，变量被写进物理在 DRAM 的 Local Memory，PTX/SASS 冒出 `LDL`/`STL` 拖崩吞吐；而如果死保零 Spill 给单线程分配太多寄存器（如从 `32` 涨到 `128`），SM 上驻留的 `warp` 会砍到 `1/4`（Occupancy 暴跌），导致切换藏不住延迟。最终按瓶颈权衡：高算力/高 ILP 偏向零 Spill，访存/延迟敏感偏向高 Occupancy。

### 8.2 Day 1–3 【编译器快拷】4 题（遮住答案闭卷练，W1-Day 7 周拷抽查）

<details>
<summary><strong>Q1（Day 1｜对应 <code>cfg-ssa.md</code> / <code>llvm-vs-mlir.md</code>）：SSA、MLIR Block Arguments 与 Out-of-SSA</strong></summary>

- **题目**：① 为何 LLVM / MLIR / Triton 中端全用 SSA？② MLIR 用 Block Arguments 替代 LLVM 显式 `phi`，解决了哪至少 2 个工程痛点？③ 生成 PTX / RISC-V 机器码前，后端怎么消掉 `phi` / Block Arguments？
- **参考要点**：
  1. **为何用 SSA**：每个虚拟变量静态只定义一次 → **Def-Use 链唯一**（省去昂贵的 Reaching Definitions 迭代，极大简化死代码消除、常量传播、CSE 等中端优化）+ 标量级 **WAR / WAW 假依赖自然消失**。
  2. **MLIR Block Arguments 优势**（任答 2–3 点）：① **取消 `phi` 必须置顶块首的特殊规则**，IR 结构更规整；② **统一函数参数与基本块入口参数**（入口块参数即函数参数）；③ 规避 **大前驱块** 下 `phi` 列表膨胀带来的查找/维护开销；④ 配合控制流跳转边传参语义更清晰，减少 Lost-Copy / 临界边拆分的心智负担。
  3. **Out-of-SSA 消除**：在每个前驱块末尾（遇到多前驱多后继的 **Critical Edge** 需先拆边）插入**平行拷贝（`copy` / `move`）**，把各分支值写到同一个目标变量/寄存器；若出现 `a = b; b = a` 环形依赖或 **Lost-Copy**（拷贝覆盖了仍要读的旧值），引入临时变量打破环，最后配合寄存器分配的 Coalescing 尽量消掉多余 `mov`。
</details>

<details>
<summary><strong>Q2（Day 2｜对应 <code>p5.md</code>）：Liveness / Available Expr 与 NPU UB 复用 4 条件</strong></summary>

- **题目**：① 写出 `Liveness` 和 `Available Expressions` 的方向、汇合算子（`∪`/`∩`）、非边界初值。② 两张中间 Tensor 安全共用同一块昇腾片上 UB / SRAM 必须同时满足哪 4 条条件？
- **参考要点**：
  1. **`Liveness`**：**后向**（`exit → entry`）、**`∪`**（May 问题宁可多留）、初值 **`∅`**（只加不删）。
     **`Available Expressions`**：**前向**（`entry → exit`）、**`∩`**（Must 问题宁可少删）、非入口初值 **全集 `U`**（入口为 `∅`，只删不加）。
  2. **UB / SRAM 复用 4 条条件**：① **活跃区间完全不相交**（A 的 Last Use 严格早于 B 的 First Def）；② **异步流水与 Double Buffer 同步完成**（`EnQue`/`DeQue`、`SetFlag`/`WaitFlag` 屏障到位，防止 WAR 踩踏）；③ **空间容量 ≥ 对齐后较大者、满足 `32B` 等硬件对齐**（原地覆写还要求逐元素无跨元素依赖）；④ **分支/循环全路径保守不重叠**（动态 Shape 无法静态确定大小时按上界预留或退回运行时内存池）。
</details>

<details>
<summary><strong>Q3（Day 3｜<code>Unroll</code> 误区 + 二维循环交换）</strong></summary>

- **题目**：① 判断正误：“`#pragma unroll` 会把整个数组塞进寄存器，所以展开倍数越大越快。” ② `for (i...) for (j...) M[i][j] = M[i-1][j+2] + 1;` 写出依赖距离向量 `(di, dj)`，判断能否交换成 `for (j...) for (i...)` 及原因。
- **参考要点**：
  1. **❌ 错误**。`Unroll` 本身只是复制展开循环体（去分支/递增 + 暴露 ILP），**大数组本身仍在显存里**；只有局部小数组（如 `buf[i]`）在展开后下标变成**编译期常量**，才能被编译器顺带拆进寄存器。展开过猛会造成**代码膨胀（I-Cache Miss）+ 多轮活跃变量重叠 → 寄存器压力暴涨甚至 Spill**。
  2. 写者 `(i-1, j+2)`，读者 `(i, j)` → 距离向量 **`(di, dj) = (i - (i-1), j - (j+2)) = (1, -2)`**。交换 `(i, j)` 后变成 **`(-2, 1)`**（外层维度变负，违背先写后读时间序）→ **❌ 严禁 Loop Interchange**。
</details>

<details>
<summary><strong>Q4（Day 3｜GPU vs 昇腾 NPU + 跨迭代依赖辨析）</strong></summary>

- **题目**：① GPU 与华为昇腾 NPU 在片上访存通路和隐藏访存延迟手段上有何本质不同？（点出 Vector / Cube 路径） ② 为什么 `p[i] = p[i+2] + 5` 是跨迭代 `WAR` 而不是 `RAW`？它和 `q[i] = q[i-1] + 5` 在“能否靠新建临时数组破局并行”上有何区别？
- **参考要点**：
  1. **GPU**：计算单元也只能算寄存器，靠**硬件隐式 `HBM → L2 → L1 → Reg`**（外加可编程 SMEM）+ **大量驻留 `warp` 零开销切换**隐藏延迟。
     **昇腾 NPU（DaVinci）**：**软件显式 DMA 搬运 + 双缓冲 Ping/Pong 流水重叠**代替 `warp` 切换；按单元分 3 条通路——**Vector**（`GM ↔ UB ↔ Vector`）、**Cube**（`GM → L1 → L0A/L0B → Cube → L0C → GM`）、**Scalar**（标量寄存器）。
  2. `p[i] = p[i+2] + 5` 在顺序执行下，**第 `i` 轮先读旧的 `p[i+2]`，第 `i+2` 轮才覆写 `p[i+2]`**——属于“先读后写”的假依赖（跨迭代 **WAR**，`d = 2`），数据本身没有流向后轮，因此**新建输出数组 `out[i] = p[i+2] + 5` 就能彻底破局并行**。而 `q[i] = q[i-1] + 5` 是“先写后读”的真依赖（跨迭代 **RAW**，`d = 1`），第 `i` 轮真的要吃第 `i-1` 轮算出的新值，**新建数组没用**，只能改算法（如并行 Scan）。
</details>
