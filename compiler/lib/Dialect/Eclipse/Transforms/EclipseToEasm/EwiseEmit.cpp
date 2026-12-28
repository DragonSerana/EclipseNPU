#include "EmitHelpers.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <cstring>

using namespace mlir;

namespace mlir::eclipse {

namespace {

template <typename EwiseOpTy>
void emitEwise(StringRef mnemonic, EwiseOpTy ewiseOp,
               llvm::raw_ostream &fileOS) {
  Value dstValue = ewiseOp.getDst();
  Value lhsValue = ewiseOp.getLhs();
  uint32_t dst = dstValue.getDefiningOp<BufOp>().getAddr();
  uint32_t lhs = lhsValue.getDefiningOp<BufOp>().getAddr();
  auto dstType = mlir::cast<MemRefType>(dstValue.getType());
  const uint32_t rows = static_cast<uint32_t>(dstType.getShape()[0]);
  const uint32_t cols = static_cast<uint32_t>(dstType.getShape()[1]);
  const char *dt = dstType.getElementType().isF32() ? " dtype=fp32" : "";

  if (auto imm = ewiseOp.getImm()) {
    float f = imm->convertToFloat();
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    fileOS << llvm::formatv(
        "{0,-15} dst={1:x} lhs={2:x} imm={3:x} rows={4:d} cols={5:d}{6}\n",
        mnemonic, dst, lhs, bits, rows, cols, dt);
    return;
  }

  Value rhsValue = ewiseOp.getRhs();
  uint32_t rhs = rhsValue.getDefiningOp<BufOp>().getAddr();
  auto rhsType = mlir::cast<MemRefType>(rhsValue.getType());
  const uint32_t blk = static_cast<uint32_t>(rhsType.getShape()[1]);
  const uint32_t stride = (rhsType.getShape()[0] == 1) ? 0u : blk;
  fileOS << llvm::formatv(
      "{0,-15} dst={1:x} lhs={2:x} rhs={3:x} rows={4:d} cols={5:d} "
      "blk={6:d} stride={7:d}{8}\n",
      mnemonic, dst, lhs, rhs, rows, cols, blk, stride, dt);
}

} // namespace

void emitEwiseOp(Operation *op, llvm::raw_ostream &fileOS) {
  if (auto ewiseOp = mlir::dyn_cast<EwiseAddOp>(op)) {
    emitEwise("ELEMENTWISE_ADD", ewiseOp, fileOS);
    return;
  }
  if (auto ewiseOp = mlir::dyn_cast<EwiseSubOp>(op)) {
    emitEwise("ELEMENTWISE_SUB", ewiseOp, fileOS);
    return;
  }
  if (auto ewiseOp = mlir::dyn_cast<EwiseMulOp>(op)) {
    emitEwise("ELEMENTWISE_MUL", ewiseOp, fileOS);
    return;
  }
  if (auto ewiseOp = mlir::dyn_cast<EwiseDivOp>(op)) {
    emitEwise("ELEMENTWISE_DIV", ewiseOp, fileOS);
    return;
  }
  llvm_unreachable("emitEwiseOp: not an elementwise op");
}

} // namespace mlir::eclipse
