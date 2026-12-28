#include "EmitHelpers.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/IR/Operation.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>

using namespace mlir;

namespace mlir::eclipse {

void emitMatmulOp(Operation *op, llvm::raw_ostream &fileOS) {
  auto matmulOp = mlir::cast<MatmulOp>(op);
  uint32_t dst = matmulOp.getDst().getDefiningOp<BufOp>().getAddr();
  uint32_t lhs = matmulOp.getLhs().getDefiningOp<BufOp>().getAddr();
  uint32_t rhs = matmulOp.getRhs().getDefiningOp<BufOp>().getAddr();
  auto lhsShape =
      mlir::cast<MemRefType>(matmulOp.getLhs().getType()).getShape();
  auto rhsShape =
      mlir::cast<MemRefType>(matmulOp.getRhs().getType()).getShape();
  uint32_t M = static_cast<uint32_t>(lhsShape[0]);
  uint32_t K = static_cast<uint32_t>(lhsShape[1]);
  uint32_t N = static_cast<uint32_t>(rhsShape[1]);
  uint32_t acc = matmulOp.getAccumulate() ? 1u : 0u;

  fileOS << llvm::formatv("{0,-15} dst={1:x} lhs={2:x} rhs={3:x} M={4:d} "
                          "N={5:d} K={6:d} acc={7:d}\n",
                          "MATMUL", dst, lhs, rhs, M, N, K, acc);
}

} // namespace mlir::eclipse
