#include "EmitHelpers.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/IR/Operation.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>

using namespace mlir;

namespace mlir::eclipse {

namespace {

const char *reduceKindName(ReduceKind k) {
  switch (k) {
  case ReduceKind::MAX:
    return "MAX";
  case ReduceKind::SUM:
    return "SUM";
  case ReduceKind::SQUARE_SUM:
    return "SQUARE_SUM";
  case ReduceKind::ARGMAX:
    return "ARGMAX";
  }
  return "UNKNOWN";
}

} // namespace

void emitReduceOp(Operation *op, llvm::raw_ostream &fileOS) {
  auto reduceOp = mlir::cast<ReduceOp>(op);
  uint32_t dst = reduceOp.getDst().getDefiningOp<BufOp>().getAddr();
  uint32_t src = reduceOp.getSrc().getDefiningOp<BufOp>().getAddr();
  auto srcTy = mlir::cast<MemRefType>(reduceOp.getSrc().getType());
  auto dstTy = mlir::cast<MemRefType>(reduceOp.getDst().getType());
  auto srcShape = srcTy.getShape();
  const char *kind = reduceKindName(reduceOp.getKind());
  const char *srcDt = srcTy.getElementType().isF32() ? " dtype=fp32" : "";
  const char *dstDt = (dstTy.getElementType() != srcTy.getElementType())
                          ? (dstTy.getElementType().isF32() ? " dstDtype=fp32"
                                                            : " dstDtype=fp16")
                          : "";

  if (Value idx = reduceOp.getIdx()) {
    uint32_t idxAddr = idx.getDefiningOp<BufOp>().getAddr();
    fileOS << llvm::formatv(
        "{0,-15} dst={1:x} idx={2:x} src={3:x} rows={4:d} cols={5:d} "
        "kind={6}{7}{8}\n",
        "REDUCE", dst, idxAddr, src, srcShape[0], srcShape[1], kind, srcDt,
        dstDt);
  } else {
    fileOS << llvm::formatv(
        "{0,-15} dst={1:x} src={2:x} rows={3:d} cols={4:d} kind={5}{6}{7}\n",
        "REDUCE", dst, src, srcShape[0], srcShape[1], kind, srcDt, dstDt);
  }
}

} // namespace mlir::eclipse
