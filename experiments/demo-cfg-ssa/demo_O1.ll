; Core function excerpt captured from Compiler Explorer (x86-64 clang 20.1.0 -O1)
; Key optimizations visible:
;   1. if-else -> branchless `select` (like GPU PTX `selp`)
;   2. Loop Rotation: entry guards `n > 0`, loop test moved to bottom of `for.body`
;   3. Self-loop `phi` referencing %inc and %acc.1 (SSA use occurs on the back-edge)
;   4. LCSSA exit merge: %acc.0.lcssa

define dso_local noundef i32 @demo(i32 noundef %n) {
entry:
  %cmp8 = icmp sgt i32 %n, 0
  br i1 %cmp8, label %for.body, label %for.cond.cleanup

for.cond.cleanup:
  %acc.0.lcssa = phi i32 [ 0, %entry ], [ %acc.1, %for.body ]
  ret i32 %acc.0.lcssa

for.body:
  %i.010 = phi i32 [ %inc, %for.body ], [ 0, %entry ]
  %acc.09 = phi i32 [ %acc.1, %for.body ], [ 0, %entry ]
  %cmp1 = icmp samesign ugt i32 %i.010, 5
  %i.0. = select i1 %cmp1, i32 %i.010, i32 1
  %acc.1 = add nuw nsw i32 %i.0., %acc.09
  %inc = add nuw nsw i32 %i.010, 1
  %exitcond.not = icmp eq i32 %inc, %n
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}
