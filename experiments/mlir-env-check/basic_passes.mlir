// RUN: mlir-opt --canonicalize --cse --convert-scf-to-cf %s | FileCheck %s
//
// W1-N5: MLIR 工具链与 FileCheck 最小自动化回归测试样例
// 覆盖 3 个经典 Pass：--canonicalize（常量折叠）、--cse（公共子表达式消除）、--convert-scf-to-cf（结构化控制流降级）

// 用例 1（正例）：2+3 应常量折叠为 5；两条相同的 (%x + 5) 应被 CSE 合并为一条，muli 复用同一 SSA 值
// CHECK-LABEL: func.func @fold_and_cse(
// CHECK-SAME:    %[[ARG0:[^:]+]]: i32) -> i32
// CHECK-NOT:     arith.constant 2
// CHECK-NOT:     arith.constant 3
// CHECK:         %[[C5:.+]] = arith.constant 5 : i32
// CHECK:         %[[ADD:.+]] = arith.addi %[[ARG0]], %[[C5]] : i32
// CHECK-NOT:     arith.addi
// CHECK:         %[[MUL:.+]] = arith.muli %[[ADD]], %[[ADD]] : i32
// CHECK:         return %[[MUL]] : i32
func.func @fold_and_cse(%x: i32) -> i32 {
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  %c5 = arith.addi %c2, %c3 : i32
  %a  = arith.addi %x, %c5 : i32
  %b  = arith.addi %x, %c5 : i32
  %res = arith.muli %a, %b : i32
  func.return %res : i32
}

// 用例 2（反例 Negative Test）：%x 与 %y 是不同输入，CSE 绝不能误合并两条 arith.addi
// CHECK-LABEL: func.func @no_cse_different_inputs(
// CHECK-SAME:    %[[X:[^:]+]]: i32, %[[Y:[^:]+]]: i32) -> i32
// CHECK:         %[[C1:.+]] = arith.constant 1 : i32
// CHECK:         %[[A:.+]] = arith.addi %[[X]], %[[C1]] : i32
// CHECK:         %[[B:.+]] = arith.addi %[[Y]], %[[C1]] : i32
// CHECK:         %[[MUL:.+]] = arith.muli %[[A]], %[[B]] : i32
// CHECK:         return %[[MUL]] : i32
func.func @no_cse_different_inputs(%x: i32, %y: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %a  = arith.addi %x, %c1 : i32
  %b  = arith.addi %y, %c1 : i32
  %res = arith.muli %a, %b : i32
  func.return %res : i32
}

// 用例 3（正例）：Day 1 菱形 scf.if 经 --convert-scf-to-cf 降级为 cf.cond_br + Block Argument
// CHECK-LABEL: func.func @scf_if_to_cf(
// CHECK-SAME:    %[[A:[^:]+]]: i32, %[[COND:[^:]+]]: i1) -> i32
// CHECK-NOT:     scf.if
// CHECK:         cf.cond_br %[[COND]], ^[[BB1:bb[0-9]+]], ^[[BB2:bb[0-9]+]]
// CHECK:       ^[[BB1]]:
// CHECK:         %[[T:.+]] = arith.addi %[[A]], %[[A]] : i32
// CHECK-NOT:     scf.yield
// CHECK:         cf.br ^[[BB3:bb[0-9]+]](%[[T]] : i32)
// CHECK:       ^[[BB2]]:
// CHECK:         %[[F:.+]] = arith.muli %[[A]], %[[A]] : i32
// CHECK-NOT:     scf.yield
// CHECK:         cf.br ^[[BB3]](%[[F]] : i32)
// CHECK:       ^[[BB3]](%[[RES:[^:]+]]: i32):
// CHECK:         return %[[RES]] : i32
func.func @scf_if_to_cf(%a: i32, %cond: i1) -> i32 {
  %res = scf.if %cond -> (i32) {
    %t = arith.addi %a, %a : i32
    scf.yield %t : i32
  } else {
    %f = arith.muli %a, %a : i32
    scf.yield %f : i32
  }
  func.return %res : i32
}
