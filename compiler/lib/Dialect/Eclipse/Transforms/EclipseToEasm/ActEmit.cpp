#include "EmitHelpers.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>

using namespace mlir;

namespace mlir::eclipse {

namespace {

template <typename UnaryOpTy>
void emitOneUnary(StringRef mnemonic, UnaryOpTy op, llvm::raw_ostream &fileOS) {
  Value dstVal = op.getDst();
  Value srcVal = op.getSrc();
  uint32_t dst = dstVal.getDefiningOp<BufOp>().getAddr();
  uint32_t src = srcVal.getDefiningOp<BufOp>().getAddr();
  auto srcTy = mlir::cast<MemRefType>(op.getSrc().getType());
  uint32_t n = 1;
  for (auto dim : srcTy.getShape())
    n *= static_cast<uint32_t>(dim);
  const char *dt = srcTy.getElementType().isF32() ? " dtype=fp32" : "";
  fileOS << llvm::formatv("{0,-15} dst={1:x} src={2:x} n={3:d}{4}\n", mnemonic,
                          dst, src, n, dt);
}

} // namespace

void emitUnaryOp(Operation *op, llvm::raw_ostream &fileOS) {
  if (auto u = mlir::dyn_cast<ReluOp>(op)) {
    emitOneUnary("RELU", u, fileOS);
    return;
  }
  if (auto u = mlir::dyn_cast<ExpOp>(op)) {
    emitOneUnary("EXP", u, fileOS);
    return;
  }
  if (auto u = mlir::dyn_cast<RsqrtOp>(op)) {
    emitOneUnary("RSQRT", u, fileOS);
    return;
  }
  if (auto u = mlir::dyn_cast<RcpOp>(op)) {
    emitOneUnary("RCP", u, fileOS);
    return;
  }
  llvm_unreachable("emitUnaryOp: not a unary op");
}

void emitCastOp(Operation *op, llvm::raw_ostream &fileOS) {
  auto c = mlir::cast<CastOp>(op);
  uint32_t dst = c.getDst().getDefiningOp<BufOp>().getAddr();
  uint32_t src = c.getSrc().getDefiningOp<BufOp>().getAddr();
  auto srcTy = mlir::cast<MemRefType>(c.getSrc().getType());
  auto dstTy = mlir::cast<MemRefType>(c.getDst().getType());
  uint32_t n = 1;
  for (auto dim : srcTy.getShape())
    n *= static_cast<uint32_t>(dim);
  fileOS << llvm::formatv(
      "{0,-15} dst={1:x} src={2:x} n={3:d} srcDtype={4} dstDtype={5}\n", "CAST",
      dst, src, n, srcTy.getElementType().isF32() ? "fp32" : "fp16",
      dstTy.getElementType().isF32() ? "fp32" : "fp16");
}

} // namespace mlir::eclipse
