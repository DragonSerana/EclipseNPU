#include "eclipse/Dialect/Eclipse/EclipseOps.h"

using namespace mlir;
using namespace mlir::eclipse;

namespace {

LogicalResult verifyUnary(Operation *op, Value src, Value dst) {
  auto srcType = mlir::dyn_cast<MemRefType>(src.getType());
  auto dstType = mlir::dyn_cast<MemRefType>(dst.getType());
  if (!srcType || !dstType)
    return op->emitOpError("operands must be MemRef types");
  if (srcType.getShape() != dstType.getShape())
    return op->emitOpError("src and dst shapes must match (")
           << srcType.getShape() << " vs " << dstType.getShape() << ")";
  if (srcType.getElementType() != dstType.getElementType())
    return op->emitOpError("src and dst element types must match");
  return success();
}

} // namespace

LogicalResult ReluOp::verify() {
  return verifyUnary(getOperation(), getSrc(), getDst());
}

LogicalResult ExpOp::verify() {
  return verifyUnary(getOperation(), getSrc(), getDst());
}

LogicalResult RsqrtOp::verify() {
  return verifyUnary(getOperation(), getSrc(), getDst());
}

LogicalResult RcpOp::verify() {
  return verifyUnary(getOperation(), getSrc(), getDst());
}

LogicalResult CastOp::verify() {
  auto srcType = mlir::dyn_cast<MemRefType>(getSrc().getType());
  auto dstType = mlir::dyn_cast<MemRefType>(getDst().getType());
  if (!srcType || !dstType)
    return emitOpError("CastOp operands must be MemRef types");
  if (srcType.getShape() != dstType.getShape())
    return emitOpError("CastOp src and dst shapes must match");
  if (srcType.getElementType() == dstType.getElementType())
    return emitOpError("CastOp src and dst element types must differ");
  return success();
}

LogicalResult MteLoadOp::verify() {
  auto srcType = mlir::dyn_cast<MemRefType>(getSrc().getType());
  auto dstType = mlir::dyn_cast<MemRefType>(getDst().getType());
  if (!srcType || !dstType)
    return emitOpError("MteLoadOp operands must be MemRef types");
  auto s = srcType.getShape();
  auto d = dstType.getShape();
  int64_t expR = getTranspose() ? s[1] : s[0];
  int64_t expC = getTranspose() ? s[0] : s[1];
  if (d[0] != expR || d[1] != expC)
    return emitOpError("MteLoadOp dst shape mismatch (expected ")
           << expR << "x" << expC << ", got " << d[0] << "x" << d[1] << ")";
  return success();
}

LogicalResult FixpipeStoreOp::verify() {
  auto srcType = mlir::dyn_cast<MemRefType>(getSrc().getType());
  auto dstType = mlir::dyn_cast<MemRefType>(getDst().getType());
  if (!srcType || !dstType)
    return emitOpError("FixpipeStoreOp operands must be MemRef types");
  if (srcType.getShape() != dstType.getShape())
    return emitOpError("FixpipeStoreOp src and dst shapes must match");
  if (Value bias = getBias()) {
    auto bType = mlir::dyn_cast<MemRefType>(bias.getType());
    if (!bType || bType.getShape()[0] != 1 ||
        bType.getShape()[1] != dstType.getShape()[1])
      return emitOpError("FixpipeStoreOp bias must have shape [1, cols]");
  }
  return success();
}

LogicalResult SetEventOp::verify() {
  if (getEvent() < 0 || getEvent() >= 8)
    return emitOpError("event id must be in [0, 7]");
  return success();
}

LogicalResult WaitEventOp::verify() {
  if (getEvent() < 0 || getEvent() >= 8)
    return emitOpError("event id must be in [0, 7]");
  return success();
}
