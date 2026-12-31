#include "LinalgToEclipseCommon.h"

#include "eclipse/Dialect/Eclipse/EclipseConstants.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

namespace mlir::eclipse {

Value toDDR(PatternRewriter &rewriter, Location loc, Value value) {
  auto type = mlir::cast<MemRefType>(value.getType());
  // 设置memref类型为ddr
  auto ddrType =
      MemRefType::get(type.getShape(), type.getElementType(), type.getLayout(),
                      rewriter.getI64IntegerAttr(DDR_MEMORY_SPACE));
  return memref::MemorySpaceCastOp::create(rewriter, loc, ddrType, value);
}

} // namespace mlir::eclipse

namespace mlir::eclipse {

Value makeDdrTile(PatternRewriter &rewriter, Location loc, Value root,
                  Value batch, OpFoldResult r0, OpFoldResult c0, int64_t rows,
                  int64_t cols) {
  auto rootType = mlir::cast<MemRefType>(root.getType());
  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  if (batch) {
    offsets = {batch, r0, c0};
    sizes = {rewriter.getIndexAttr(1), rewriter.getIndexAttr(rows),
             rewriter.getIndexAttr(cols)};
    strides = {rewriter.getIndexAttr(1), rewriter.getIndexAttr(1),
               rewriter.getIndexAttr(1)};
    auto resType = memref::SubViewOp::inferRankReducedResultType(
        {rows, cols}, rootType, offsets, sizes, strides);
    return memref::SubViewOp::create(rewriter, loc, resType, root, offsets,
                                     sizes, strides);
  }
  offsets = {r0, c0};
  sizes = {rewriter.getIndexAttr(rows), rewriter.getIndexAttr(cols)};
  strides = {rewriter.getIndexAttr(1), rewriter.getIndexAttr(1)};
  return memref::SubViewOp::create(rewriter, loc, root, offsets, sizes,
                                   strides);
}

} // namespace mlir::eclipse
