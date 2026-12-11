// down_proj 全形状：A[128,4864] × B[4864,896]（Qwen2.5-0.5B 的 FFN 第二层）。
// H3.3 matmul 的验收用例：K=4864 必须分块，N=896 的累加器 224KB 放得进 SRAM。
func.func @down_proj_128(%A: tensor<128x4864xf16>, %B: tensor<4864x896xf16>)
    -> tensor<128x896xf16> {
  %init = tensor.empty() : tensor<128x896xf16>
  %r = linalg.matmul ins(%A, %B : tensor<128x4864xf16>, tensor<4864x896xf16>)
                     outs(%init : tensor<128x896xf16>) -> tensor<128x896xf16>
  return %r : tensor<128x896xf16>
}
