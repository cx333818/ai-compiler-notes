"""
W1-N4 Part 2 实操脚本：MatMul + ReLU 的 TensorIR 手动调度变换
环境适配：本地 mlc-ai-nightly-cpu (TVM 0.26, 使用 s_tir / T.sblock 命名，等价 MLC 教材里的 tir / T.block)

目标：
  1. 每调用 1 个调度原语（split / reorder / reverse_compute_at / decompose_reduction），
     立刻打印 Before/After 的 TVMScript 循环结构对照；
  2. 每个版本都与 NumPy 真值做数值精度校验（np.testing.assert_allclose）；
  3. 实测 Baseline / Tiled / Tiled+Fused / +Decompose+Parallel 四档耗时对比表；
  4. 打印 Lower 后的缓冲分配，亲眼验证中间矩阵 Y 如何从 512x512 (1 MB) 压缩为 8 个 float (32 B)。

注：本脚本所有 Python 语法均附带 C / CUDA 语义注释，无需 Python 基础也能逐行看懂。
"""

import numpy as np
import tvm
import tvm.s_tir  # 载入可调度 TensorIR 模块（TVM 0.27 中叫 s_tir，等价教材里的 tir）
from tvm.script import tirx as T

# ==============================================================================
# 0. 参数与工具函数（当作 C 里的头文件辅助函数）
# ==============================================================================
N = 512  # 矩阵维度 512x512；中间矩阵 Y 占 512*512*4B = 1 MB（远超 CPU L1/L2 Cache）


def build_tir_module(mod, target="llvm"):
    """把 TensorIR 编译成当前 CPU 可执行机器码（等价 clang / nvcc 编译）"""
    ex = tvm.compile(mod, target=target)
    return ex.jit() if hasattr(ex, "jit") else ex


def to_tvm_buffer(np_array, dev):
    """把 NumPy 数组包装成 TVM 运行时张量（等价 cudaMemcpy / 创建内存句柄）"""
    if hasattr(tvm.runtime, "tensor"):
        return tvm.runtime.tensor(np_array, dev)
    return tvm.nd.array(np_array, dev)


def eval_and_verify(mod, name, a_np, b_np, ref_c_np, dev, number=3, repeat=3):
    """
    编译 + 精度校验 + 计时：
      - number: 每次计时循环连续跑几遍函数
      - repeat: 重复测几轮取均值（自动含 warmup，类似 CUDA Event 测速）
    """
    rt_mod = build_tir_module(mod, target="llvm")
    a_nd = to_tvm_buffer(a_np, dev)
    b_nd = to_tvm_buffer(b_np, dev)
    c_nd = to_tvm_buffer(np.zeros((N, N), dtype="float32"), dev)

    # 1) 执行一次并与 NumPy 参考真值逐元素核对（误差超过 1e-4 直接报错中止）
    rt_mod["mm_relu"](a_nd, b_nd, c_nd)
    np.testing.assert_allclose(c_nd.numpy(), ref_c_np, rtol=1e-4, atol=1e-4)

    # 2) 用 TVM 内置高精度计时器测平均耗时（秒 -> 毫秒 ms）
    evaluator = rt_mod.time_evaluator("mm_relu", dev, number=number, repeat=repeat)
    mean_ms = evaluator(a_nd, b_nd, c_nd).mean * 1000.0
    print(f"[PASS] {name:<30s} | allclose 通过 | 平均耗时: {mean_ms:8.3f} ms")
    return mean_ms


# ==============================================================================
# 1. 定义原始 TensorIR（Baseline）：MatMul + ReLU 两段独立循环
#    C/CUDA 对应：
#      @tvm.script.ir_module  -> 声明一个编译器 IR 模块容器
#      @T.prim_func           -> 声明一个底层内核函数（等价 __global__ / C 函数）
#      tirx.noalias: True     -> 等价 C 里的 __restrict__，承诺 A/B/C 指针互不重叠
#      T.sblock               -> TVM 0.26 的可调度计算块（等价教材里的 T.block）
# ==============================================================================
@tvm.script.ir_module
class MMReluModule:
    @T.prim_func(s_tir=True)
    def mm_relu(
        A: T.Buffer((512, 512), "float32"),
        B: T.Buffer((512, 512), "float32"),
        C: T.Buffer((512, 512), "float32"),
    ):
        T.func_attr({"tirx.noalias": True})
        # 中间结果矩阵 Y（未融合前逻辑上是整张 512x512 = 1 MB 的大数组）
        Y = T.sblock_alloc_buffer((512, 512), "float32")

        # 计算块 1：MatMul（Y[i, j] = sum_k A[i, k] * B[k, j]）
        for i, j, k in T.grid(512, 512, 512):
            with T.sblock("Y"):
                # S=spatial(输出坐标，互不冲突), R=reduce(累加归约轴，同址读写)
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    Y[vi, vj] = T.float32(0)
                Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]

        # 计算块 2：ReLU（单独再扫一遍整张 Y，写进输出 C）
        for i, j in T.grid(512, 512):
            with T.sblock("C"):
                vi, vj = T.axis.remap("SS", [i, j])
                C[vi, vj] = T.max(Y[vi, vj], T.float32(0))


def print_ir(title, mod):
    print("\n" + "=" * 78)
    print(f">>> {title}")
    print("=" * 78)
    print(mod.script())


def main():
    print(f"TVM Version: {tvm.__version__} | Matrix Shape: {N}x{N} (float32)")
    dev = tvm.cpu(0)

    # 准备随机测试数据（固定随机种子 42，保证每次运行复现完全一致）
    rng = np.random.default_rng(42)
    a_np = rng.standard_normal((N, N)).astype("float32")
    b_np = rng.standard_normal((N, N)).astype("float32")
    # 黄金参考真值：NumPy 矩阵乘 @ 后再逐元素取 max(..., 0)
    ref_c_np = np.maximum(a_np @ b_np, 0.0).astype("float32")

    results = []  # Python list，等价 C++ std::vector，用来记录每档耗时

    # --------------------------------------------------------------------------
    # Stage 0: Baseline（未做任何变换）
    # --------------------------------------------------------------------------
    print_ir("Stage 0 [Baseline] 原始两段独立循环", MMReluModule)
    t_base = eval_and_verify(MMReluModule, "0. Baseline (Naive)", a_np, b_np, ref_c_np, dev)
    results.append(("0. Baseline (Naive)", t_base))

    # 创建调度器（注意：Schedule 会在 sch.mod 上逐步原地修改 IR）
    sch = tvm.s_tir.Schedule(MMReluModule)

    # 抓出计算块 Y 的句柄，以及它外面的 3 层循环句柄 (i, j, k)
    # Python 元组拆包：等价 C++ 的 auto [i, j, k] = sch.get_loops(block_Y);
    block_Y = sch.get_sblock("Y", func_name="mm_relu")
    i, j, k = sch.get_loops(block_Y)

    # --------------------------------------------------------------------------
    # Stage 1a: split（循环切分，Tiling 的第一步）
    #   factors=[None, 8] 含义：内层块宽固定 8，外层块数 None 表示自动推导（512/8 = 64）
    # --------------------------------------------------------------------------
    j0, j1 = sch.split(j, factors=[None, 8])
    print_ir("Stage 1a [After split(j, [None, 8])] 拆出外层块 j0(64) 与内层 j1(8)", sch.mod)

    # --------------------------------------------------------------------------
    # Stage 1b: reorder（循环换序：把 k 提到 j1 外面）
    #   换序后最内层变成 j1 (0..8)：B[k, j0*8 + j1] 变成连续访存！Cache 命中率暴涨
    # --------------------------------------------------------------------------
    sch.reorder(j0, k, j1)
    # 破坏性反例（取消下行注释可亲眼验证：对 reduce 轴 k 强行无锁并行会被 TVM ScheduleError 拦截！）
    # sch.parallel(k)
    print_ir("Stage 1b [After reorder(j0, k, j1)] Tiling 完成：B 按行连续访问", sch.mod)
    t_tiled = eval_and_verify(sch.mod, "1. Tiled (split+reorder)", a_np, b_np, ref_c_np, dev)
    results.append(("1. Tiled (split+reorder)", t_tiled))

    # --------------------------------------------------------------------------
    # Stage 2: reverse_compute_at（循环级融合）
    #   把消费者 block_C (ReLU) 塞进生产者 block_Y 的 j0 循环内部！
    #   每算完一小块 8 个 float 的 Y，趁数据还热乎在 L1/寄存器，立刻算 ReLU 写出 C
    # --------------------------------------------------------------------------
    block_C = sch.get_sblock("C", func_name="mm_relu")
    sch.reverse_compute_at(block_C, j0)
    print_ir("Stage 2 [After reverse_compute_at(C, j0)] Tiled + Fused 循环级融合", sch.mod)
    t_fused = eval_and_verify(
        sch.mod, "2. Tiled + Fused (rev_at)", a_np, b_np, ref_c_np, dev
    )
    results.append(("2. Tiled + Fused (rev_at)", t_fused))

    # --------------------------------------------------------------------------
    # Stage 3: parallel(i) + decompose_reduction（完整优化演示）
    #   注意顺序细节（活教材！）：
    #     必须先对空间轴 i 做 parallel(i)，此时 Y 块还带着 with T.init()，编译器能证明
    #     它是完整的归约块，多核无锁并行合法；若先拆掉 init，Y_update 失去完整性会被报错拦截！
    #   然后再用 decompose_reduction 把清零初始化拆到 k 循环外，消掉内层 k == 0 判断。
    # --------------------------------------------------------------------------
    i_loop = sch.get_loops(block_Y)[0]
    sch.parallel(i_loop)
    sch.decompose_reduction(block_Y, k)
    print_ir("Stage 3 [After parallel(i) + decompose_reduction(Y, k)] 并行 + 初始化外提", sch.mod)
    t_opt = eval_and_verify(
        sch.mod, "3. +Parallel(i) +Decompose", a_np, b_np, ref_c_np, dev
    )
    results.append(("3. +Parallel(i) +Decompose", t_opt))

    # --------------------------------------------------------------------------
    # 4. 铁证展示：经 CompactBufferAllocation 后，观察 Y 如何从 512x512 压缩到 8 个 float！
    # --------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(">>> [铁证] 经 CompactBufferAllocation 压缩后，观察中间缓冲 Y 的实际分配大小")
    print("=" * 78)
    try:
        compact_pipeline = tvm.transform.Sequential([
            tvm.s_tir.transform.PlanAndUpdateBufferAllocationLocation(),
            tvm.s_tir.transform.ConvertBlocksToOpaque(),
            tvm.s_tir.transform.CompactBufferAllocation(),
        ])
        compacted = compact_pipeline(sch.mod)
        for line in compacted.script().splitlines():
            if "alloc_buffer" in line or "allocate" in line or "for j_0" in line or "for i" in line:
                print("  ", line)
    except Exception as e:
        print(f"  (CompactBufferAllocation 打印跳过: {e})")

    # --------------------------------------------------------------------------
    # 4b. 加餐消融实验：对比 TILE_J = 16 / 32（对齐 64B Cache Line 与寄存器累加器数量）
    # --------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(">>> [消融实验] 对比内层 Tile 宽度 TILE_J = 8 / 16 / 32（Stage 3 完整调度）")
    print("=" * 78)
    for tile_j in (16, 32):
        sch_t = tvm.s_tir.Schedule(MMReluModule)
        b_y = sch_t.get_sblock("Y", func_name="mm_relu")
        b_c = sch_t.get_sblock("C", func_name="mm_relu")
        li, lj, lk = sch_t.get_loops(b_y)
        lj0, lj1 = sch_t.split(lj, factors=[None, tile_j])
        sch_t.reorder(lj0, lk, lj1)
        sch_t.reverse_compute_at(b_c, lj0)
        sch_t.parallel(sch_t.get_loops(b_y)[0])
        sch_t.decompose_reduction(b_y, lk)
        t_tile = eval_and_verify(
            sch_t.mod, f"3b. Stage3 (TILE_J={tile_j})", a_np, b_np, ref_c_np, dev
        )
        results.append((f"3b. Stage3 (TILE_J={tile_j})", t_tile))

    # --------------------------------------------------------------------------
    # 5. 汇总耗时对比表
    # --------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"{'阶段 (Schedule Stage)':<32s} | {'平均耗时 (ms)':>12s} | {'相对 Baseline 加速比':>18s}")
    print("-" * 78)
    for label, ms in results:
        speedup = t_base / ms if ms > 0 else 0.0
        print(f"{label:<32s} | {ms:12.3f} | {speedup:17.2f}x")
    print("=" * 78)


if __name__ == "__main__":
    main()
