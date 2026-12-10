#ifndef ECLIPSE_CONVERTLINALGTOECLIPSE_COMMON_H
#define ECLIPSE_CONVERTLINALGTOECLIPSE_COMMON_H

#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace eclipse {

constexpr uint32_t tileK = 16;

/// 把 bufferize 后默认空间 0 的 memref 显式转成 DDR（空间 1）。
Value toDDR(PatternRewriter &rewriter, Location loc, Value value);

/// 从 2D 或 3D 的 DDR 视图切一个 2D tile：batch 非空时 root 是 [B, ...]，
/// 按 batch 切并做 rank reduction（3D → 2D）。
Value makeDdrTile(PatternRewriter &rewriter, Location loc, Value root,
                  Value batch, OpFoldResult r0, OpFoldResult c0, int64_t rows,
                  int64_t cols);

} // namespace eclipse
} // namespace mlir

#endif // ECLIPSE_CONVERTLINALGTOECLIPSE_COMMON_H
