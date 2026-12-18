// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse | %FileCheck %s

// silu 在 linalg 里没有具名 op（SwiGLU 拆出来就是这段），两种等价写法都要认：
//   x / (1 + exp(-x))
//   x * (1 / (1 + exp(-x)))
// CHECK: eclipse.act {{.*}}kind = silu
// CHECK: eclipse.act {{.*}}kind = silu
// 相邻的 relu 不能被误认成 silu
// CHECK: eclipse.act {{.*}}kind = relu

#id = affine_map<(d0, d1) -> (d0, d1)>

func.func @silu_div(%A: tensor<16x16xf16>) -> tensor<16x16xf16> {
  %init = tensor.empty() : tensor<16x16xf16>
  %r = linalg.generic {indexing_maps = [#id, #id],
                       iterator_types = ["parallel", "parallel"]}
      ins(%A : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) {
  ^bb0(%in: f16, %out: f16):
    %neg = arith.negf %in : f16
    %e = math.exp %neg : f16
    %one = arith.constant 1.0 : f16
    %den = arith.addf %one, %e : f16
    %r = arith.divf %in, %den : f16
    linalg.yield %r : f16
  } -> tensor<16x16xf16>
  return %r : tensor<16x16xf16>
}

func.func @silu_mul(%A: tensor<16x16xf16>) -> tensor<16x16xf16> {
  %init = tensor.empty() : tensor<16x16xf16>
  %r = linalg.generic {indexing_maps = [#id, #id],
                       iterator_types = ["parallel", "parallel"]}
      ins(%A : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) {
  ^bb0(%in: f16, %out: f16):
    %neg = arith.negf %in : f16
    %e = math.exp %neg : f16
    %one = arith.constant 1.0 : f16
    %den = arith.addf %e, %one : f16
    %sig = arith.divf %one, %den : f16
    %r = arith.mulf %in, %sig : f16
    linalg.yield %r : f16
  } -> tensor<16x16xf16>
  return %r : tensor<16x16xf16>
}

func.func @relu_still(%A: tensor<16x16xf16>) -> tensor<16x16xf16> {
  %init = tensor.empty() : tensor<16x16xf16>
  %r = linalg.generic {indexing_maps = [#id, #id],
                       iterator_types = ["parallel", "parallel"]}
      ins(%A : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) {
  ^bb0(%in: f16, %out: f16):
    %zero = arith.constant 0.0 : f16
    %m = arith.maximumf %in, %zero : f16
    linalg.yield %m : f16
  } -> tensor<16x16xf16>
  return %r : tensor<16x16xf16>
}
