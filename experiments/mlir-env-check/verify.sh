#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="/usr/lib/llvm-19/bin:$PATH"

echo "=== [1/4] 检查 MLIR/LLVM 核心二进制 ==="
for tool in mlir-opt FileCheck mlir-translate mlir-tblgen clang ld.lld; do
  command -v "$tool" >/dev/null 2>&1 || { echo "[FAIL] 缺少工具: $tool"; exit 1; }
  echo "[OK] $tool -> $(command -v "$tool")"
done
mlir-opt --version | head -n 2
FileCheck --version | head -n 2
mlir-translate --version | head -n 2

echo ""
echo "=== [2/4] 检查 Out-of-tree CMake SDK（W3-W5 必需） ==="
MLIR_CFG="/usr/lib/llvm-19/lib/cmake/mlir/MLIRConfig.cmake"
LLVM_CFG="/usr/lib/llvm-19/lib/cmake/llvm/LLVMConfig.cmake"
MLIR_HDR="/usr/lib/llvm-19/include/mlir/IR/BuiltinOps.h"
for f in "$MLIR_CFG" "$LLVM_CFG" "$MLIR_HDR"; do
  [[ -f "$f" ]] || { echo "[FAIL] 缺少开发文件: $f"; exit 1; }
  echo "[OK] $f"
done

echo ""
echo "=== [3/4] 跑通 mlir-opt + FileCheck 正反例回归测试 ==="
mlir-opt --canonicalize --cse --convert-scf-to-cf "$SCRIPT_DIR/basic_passes.mlir" \
  | FileCheck "$SCRIPT_DIR/basic_passes.mlir"
echo "[OK] basic_passes.mlir FileCheck 绿灯通过 (exit 0)"

echo ""
echo "=== [4/4] 验证端到端导出 LLVM IR（mlir-translate 出口冒烟） ==="
mlir-opt --canonicalize --cse --convert-scf-to-cf \
  --convert-cf-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts "$SCRIPT_DIR/basic_passes.mlir" \
  | mlir-translate --mlir-to-llvmir \
  | grep -q "phi i32"
echo "[OK] mlir-translate --mlir-to-llvmir 成功导出真 LLVM IR（含 phi 还原）"

echo ""
echo "ALL CHECKS PASSED!"
