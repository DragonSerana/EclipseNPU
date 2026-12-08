// REDUCE ARGMAX: A[128,512] 沿 K 取最大值和它的下标（lm_head 的逐行 argmax）。
// 双输出：(值 f16, 索引 i32)。linalg 没有 argmax 标准 op，这里用 linalg.index
// + cmpf/select 表达“更大者胜”，lowering 认这个形状（ReduceLowering.cpp）。
func.func @reduce_argmax_128(%A: tensor<128x512xf16>) -> (tensor<128x1xf16>, tensor<128x1xi32>) {
  %initv = tensor.empty() : tensor<128x1xf16>
  %initi = tensor.empty() : tensor<128x1xi32>
  %v, %i = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, 0)>,
                       affine_map<(d0, d1) -> (d0, 0)>],
      iterator_types = ["parallel", "reduction"]}
      ins(%A : tensor<128x512xf16>)
      outs(%initv, %initi : tensor<128x1xf16>, tensor<128x1xi32>) {
  ^bb0(%in: f16, %val: f16, %idx: i32):
    %pos = linalg.index 1 : index
    %pos32 = arith.index_cast %pos : index to i32
    %gt = arith.cmpf ogt, %in, %val : f16
    %v = arith.select %gt, %in, %val : f16
    %i = arith.select %gt, %pos32, %idx : i32
    linalg.yield %v, %i : f16, i32
  } -> (tensor<128x1xf16>, tensor<128x1xi32>)
  return %v, %i : tensor<128x1xf16>, tensor<128x1xi32>
}
