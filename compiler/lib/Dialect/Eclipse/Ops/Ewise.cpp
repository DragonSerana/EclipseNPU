#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "llvm/Support/LogicalResult.h"

using namespace mlir;
using namespace mlir::eclipse;

namespace {

LogicalResult verifyEwiseShapes(Operation *op, Value lhs, Value rhs, Value dst,
                                std::optional<APFloat> imm) {
  auto lhsType = mlir::dyn_cast<MemRefType>(lhs.getType());
  auto dstType = mlir::dyn_cast<MemRefType>(dst.getType());
  if (!lhsType || !dstType)
    return op->emitOpError("operands must be MemRef types");
  if (lhsType.getShape() != dstType.getShape())
    return op->emitOpError("lhs and dst shapes must match (")
           << lhsType.getShape() << " vs " << dstType.getShape() << ")";
  if (lhsType.getElementType() != dstType.getElementType())
    return op->emitOpError("lhs and dst element types must match");
  if (dstType.getRank() != 2)
    return op->emitOpError("dst must be rank-2");

  bool hasRhs = (rhs != Value());
  bool hasImm = imm.has_value();
  if (hasRhs == hasImm)
    return op->emitOpError("requires exactly one of rhs operand or imm attr");

  if (hasRhs) {
    auto rhsType = mlir::dyn_cast<MemRefType>(rhs.getType());
    if (!rhsType || rhsType.getRank() != 2)
      return op->emitOpError("rhs must be rank-2 MemRef");
    if (rhsType.getElementType() != lhsType.getElementType())
      return op->emitOpError("rhs and lhs element types must match");
    auto dstShape = dstType.getShape();
    auto rhsShape = rhsType.getShape();
    if (rhsShape[0] != 1 && rhsShape[0] != dstShape[0])
      return op->emitOpError("rhs rows must be 1 or match dst rows (")
             << rhsShape[0] << " vs " << dstShape[0] << ")";
    if (rhsShape[1] <= 0 || dstShape[1] % rhsShape[1] != 0)
      return op->emitOpError(
                 "dst row width must be a multiple of rhs row width (")
             << dstShape[1] << " vs " << rhsShape[1] << ")";
  }
  return success();
}

} // namespace

LogicalResult EwiseAddOp::verify() {
  return verifyEwiseShapes(getOperation(), getLhs(), getRhs(), getDst(),
                           getImm());
}

LogicalResult EwiseSubOp::verify() {
  return verifyEwiseShapes(getOperation(), getLhs(), getRhs(), getDst(),
                           getImm());
}

LogicalResult EwiseMulOp::verify() {
  return verifyEwiseShapes(getOperation(), getLhs(), getRhs(), getDst(),
                           getImm());
}

LogicalResult EwiseDivOp::verify() {
  return verifyEwiseShapes(getOperation(), getLhs(), getRhs(), getDst(),
                           getImm());
}
