"""
W1-N4 Part 3 实操脚本：Relax 图级融合最小示例（Linear + Bias + ReLU）
目标：
  亲眼观察编译器如何通过 4 个标准 Pass，把 3 个独立算子变成 1 个融合算子：
    1. 原始 Relax 计算图（R.dataflow 内 3 个高层算子）
    2. LegalizeOps          -> 降维为 3 次独立 R.call_tir（相当于发射 3 个独立 Kernel）
    3. AnnotateTIROpPattern -> 自动给每个底层算子打标签（如 kOutEWiseFusable / kBroadcast / kElemWise）
    4. FuseOps              -> 图级融合：在计算图层把 3 个算子打包成一个融合子图函数
    5. FuseTIR              -> 落到循环层：把 3 个 PrimFunc 合并为 1 个 PrimFunc，交给 TensorIR 做循环级融合

注：Python 语法均附带 C / 编译器语义注释。
"""

import tvm
from tvm import relax
from tvm.script import relax as R


# ==============================================================================
# 1. 定义计算图（Linear + Bias + ReLU）
#    维度选取大模型推理常见形状：M=128 (token数), K=1024, N=4096, float16 (每元素 2 字节)
# ==============================================================================
@tvm.script.ir_module
class LinearBiasRelu:
    @R.function
    def main(
        x: R.Tensor((128, 1024), "float16"),
        w: R.Tensor((1024, 4096), "float16"),
        b: R.Tensor((4096,), "float16"),
    ) -> R.Tensor((128, 4096), "float16"):
        # R.dataflow() 划定“纯数据流无副作用区域”：
        # 等价告诉编译器：这片大括号里全是对张量的纯数学计算（没有打印、没有改外部全局变量），
        # 可以放心做图级算子融合和死代码消除！
        with R.dataflow():
            lv0 = R.matmul(x, w)   # 算子 1: (128, 1024) @ (1024, 4096) -> (128, 4096)
            lv1 = R.add(lv0, b)    # 算子 2: 加偏置 (广播到 128 行)      -> (128, 4096)
            gv = R.nn.relu(lv1)    # 算子 3: 逐元素 ReLU                -> (128, 4096)
            R.output(gv)           # 只有标了 R.output 的 gv 会走出 dataflow 块；lv0/lv1 都是内部局部量
        return gv


def show_section(title, mod):
    print("\n" + "=" * 78)
    print(f">>> {title}")
    print("=" * 78)
    print(mod.script())


def main():
    mod = LinearBiasRelu
    show_section("Step 0: 原始 Relax 计算图（3 个独立高层算子）", mod)

    # Step 1: LegalizeOps —— 把高层图算子翻译成 3 个底层 TensorIR PrimFunc + 3 次 R.call_tir
    mod = relax.transform.LegalizeOps()(mod)
    show_section("Step 1: LegalizeOps 后（3 次独立 R.call_tir = 3 次 Kernel Launch）", mod)

    # Step 2: AnnotateTIROpPattern + FuseOps —— 图级融合（决定“谁和谁打包成一组”）
    mod = relax.transform.AnnotateTIROpPattern()(mod)
    mod = relax.transform.FuseOps()(mod)
    show_section("Step 2: FuseOps 后（图级融合：打包成一个 fused 子图函数，只剩 1 次调用！）", mod)

    # Step 3: FuseTIR —— 把子图内的 3 个 PrimFunc 真正合并成 1 个 PrimFunc（交棒给 TensorIR 循环融合）
    mod = relax.transform.FuseTIR()(mod)
    show_section("Step 3: FuseTIR 后（3 合 1 成单个 PrimFunc，只剩 1 次 R.call_tir！）", mod)


if __name__ == "__main__":
    main()
