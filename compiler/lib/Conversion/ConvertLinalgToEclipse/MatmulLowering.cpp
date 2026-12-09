#include "LinalgToEclipseCommon.h"
#include "LinalgToEclipsePatterns.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/Support/ErrorHandling.h"
#include <cstdint>

using namespace mlir;

namespace mlir::eclipse {

namespace {

/// lhs [M,K]，rhs 按 transB 取 [K,N] 或 [N,K]，dst [M,N]。
/// K 按 tileK 切成 scf.for，首块 acc=false 其余 acc=true，dst tile 驻留 SRAM。
LogicalResult lowerMatmulTiles(Operation *op, PatternRewriter &rewriter,
                               Value lhs, Value rhs, Value dst, bool transB) {
  Location loc = op->getLoc();

  Value lhsDDR = toDDR(rewriter, loc, lhs);
  Value rhsDDR = toDDR(rewriter, loc, rhs);
  Value dstDDR = toDDR(rewriter, loc, dst);

  auto lhsType = mlir::cast<MemRefType>(lhs.getType());
  auto rhsType = mlir::cast<MemRefType>(rhs.getType());
  auto dstType = mlir::cast<MemRefType>(dst.getType());

  const int64_t m = lhsType.getShape()[0];
  const int64_t k = lhsType.getShape()[1];
  const int64_t n = transB ? rhsType.getShape()[0] : rhsType.getShape()[1];

  if (k % tileK != 0)
    return failure();

  auto elemTy = lhsType.getElementType();
  auto lhsTileType = MemRefType::get({m, tileK}, elemTy);
  auto rhsTileType = transB ? MemRefType::get({n, tileK}, rhsType.getElementType())
                            : MemRefType::get({tileK, n}, rhsType.getElementType());
  auto dstTileType = MemRefType::get({m, n}, dstType.getElementType());

  const int64_t tile = k / tileK;
  Value lhsSram = memref::AllocOp::create(rewriter, loc, lhsTileType);
  Value rhsSram = memref::AllocOp::create(rewriter, loc, rhsTileType);
  Value dstSram = memref::AllocOp::create(rewriter, loc, dstTileType);

  // 剥离首块：首块不放进 scf.for，也不累加，避免 SRAM 里的垃圾值
  SmallVector<OpFoldResult> offsets0Lhs = {rewriter.getIndexAttr(0),
                                           rewriter.getIndexAttr(0)};
  SmallVector<OpFoldResult> sizes0Lhs = {rewriter.getIndexAttr(m),
                                         rewriter.getIndexAttr(tileK)};
  SmallVector<OpFoldResult> strides2 = {rewriter.getIndexAttr(1),
                                        rewriter.getIndexAttr(1)};

  Value sub0Lhs = memref::SubViewOp::create(rewriter, loc, lhsDDR, offsets0Lhs,
                                            sizes0Lhs, strides2);

  SmallVector<OpFoldResult> offsets0Rhs =
      transB ? SmallVector<OpFoldResult>{rewriter.getIndexAttr(0),
                                         rewriter.getIndexAttr(0)}
             : SmallVector<OpFoldResult>{rewriter.getIndexAttr(0),
                                         rewriter.getIndexAttr(0)};
  SmallVector<OpFoldResult> sizes0Rhs =
      transB ? SmallVector<OpFoldResult>{rewriter.getIndexAttr(n),
                                         rewriter.getIndexAttr(tileK)}
             : SmallVector<OpFoldResult>{rewriter.getIndexAttr(tileK),
                                         rewriter.getIndexAttr(n)};

  Value sub0Rhs = memref::SubViewOp::create(rewriter, loc, rhsDDR, offsets0Rhs,
                                            sizes0Rhs, strides2);

  DmaLoadOp::create(rewriter, loc, sub0Lhs, lhsSram);
  DmaLoadOp::create(rewriter, loc, sub0Rhs, rhsSram);
  SyncOp::create(rewriter, loc);

  MatmulOp::create(rewriter, loc, lhsSram, rhsSram, dstSram,
                   rewriter.getBoolAttr(false), rewriter.getBoolAttr(false),
                   rewriter.getBoolAttr(transB));
  SyncOp::create(rewriter, loc);


  if (tile > 1) {
    Value lb = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value ub = arith::ConstantIndexOp::create(rewriter, loc, tile);
    Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);

    auto forOp = scf::ForOp::create(rewriter, loc, lb, ub, step);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(forOp.getBody());

      Value iv = forOp.getInductionVar();
      Value tkc = arith::ConstantIndexOp::create(rewriter, loc, tileK);
      Value ik = arith::MulIOp::create(rewriter, loc, iv, tkc);

      SmallVector<OpFoldResult> offsetsLhs = {rewriter.getIndexAttr(0), ik};
      SmallVector<OpFoldResult> sizesLhs = {rewriter.getIndexAttr(m),
                                            rewriter.getIndexAttr(tileK)};
      SmallVector<OpFoldResult> strides2 = {rewriter.getIndexAttr(1),
                                            rewriter.getIndexAttr(1)};

      Value lhsDDRTile = memref::SubViewOp::create(rewriter, loc, lhsDDR,
                                                   offsetsLhs, sizesLhs, strides2);

      SmallVector<OpFoldResult> offsetsRhs =
          transB ? SmallVector<OpFoldResult>{rewriter.getIndexAttr(0), ik}
                 : SmallVector<OpFoldResult>{ik, rewriter.getIndexAttr(0)};
      SmallVector<OpFoldResult> sizesRhs =
          transB ? SmallVector<OpFoldResult>{rewriter.getIndexAttr(n),
                                             rewriter.getIndexAttr(tileK)}
                 : SmallVector<OpFoldResult>{rewriter.getIndexAttr(tileK),
                                             rewriter.getIndexAttr(n)};

      Value rhsDDRTile = memref::SubViewOp::create(rewriter, loc, rhsDDR,
                                                   offsetsRhs, sizesRhs, strides2);

      DmaLoadOp::create(rewriter, loc, lhsDDRTile, lhsSram);
      DmaLoadOp::create(rewriter, loc, rhsDDRTile, rhsSram);
      SyncOp::create(rewriter, loc);

      MatmulOp::create(rewriter, loc, lhsSram, rhsSram, dstSram,
                       rewriter.getBoolAttr(true), rewriter.getBoolAttr(false),
                       rewriter.getBoolAttr(transB));
      SyncOp::create(rewriter, loc);
    }
  }

  DmaStoreOp::create(rewriter, loc, dstSram, dstDDR);
  SyncOp::create(rewriter, loc);

  memref::DeallocOp::create(rewriter, loc, dstSram);
  memref::DeallocOp::create(rewriter, loc, rhsSram);
  memref::DeallocOp::create(rewriter, loc, lhsSram);

  rewriter.eraseOp(op);
  return success();
}

class MatmulLowering : public OpRewritePattern<linalg::MatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    return lowerMatmulTiles(op, rewriter, op.getInputs()[0], op.getInputs()[1],
                            op.getOutputs()[0], /*transB=*/false);
  }
};

/// linalg 没有 matmul_transpose_b 具名 op（这个 MLIR 版本里不存在），
/// KV cache 布局下 `Q @ K^T` 只能写成 generic：
///   iterators = [parallel, parallel, reduction]
///   maps      = [(d0,d1)->(d0,d1), (d0,d1,d2)->(d2,d1), (d0,d1,d2)->(d0,d2)]
///   body      = addf(mulf(lhs, rhs), acc)
/// 认出来后就是 ISA 的 MATMUL{transB=1}，不需要先物理转置 K。
class GenericMatmulLowering : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 2 || op.getOutputs().size() != 1)
      return failure();

    auto iterators = op.getIteratorTypesArray();
    if (iterators.size() != 3 ||
        iterators[0] != utils::IteratorType::parallel ||
        iterators[1] != utils::IteratorType::parallel ||
        iterators[2] != utils::IteratorType::reduction)
      return failure();

    auto maps = op.getIndexingMapsArray();
    if (maps.size() != 3)
      return failure();

    auto ctx = op.getContext();
    AffineExpr d0 = getAffineDimExpr(0, ctx);
    AffineExpr d1 = getAffineDimExpr(1, ctx);
    AffineExpr d2 = getAffineDimExpr(2, ctx);

    // 输出必须是 [M,N]：下标 (d0,d2)
    if (maps[2].getNumResults() != 2 || maps[2].getResult(0) != d0 ||
        maps[2].getResult(1) != d2)
      return failure();

    // lhs 必须是 [M,K]：下标 (d0,d1)
    if (maps[0].getNumResults() != 2 || maps[0].getResult(0) != d0 ||
        maps[0].getResult(1) != d1)
      return failure();

    // rhs 要么 [K,N] 下标 (d1,d2)，要么 [N,K] 下标 (d2,d1)
    bool transB = false;
    if (maps[1].getNumResults() == 2 && maps[1].getResult(0) == d1 &&
        maps[1].getResult(1) == d2) {
      transB = false;
    } else if (maps[1].getNumResults() == 2 && maps[1].getResult(0) == d2 &&
               maps[1].getResult(1) == d1) {
      transB = true;
    } else {
      return failure();
    }

    Block *body = op.getBody();
    Value lhsArg = body->getArgument(0);
    Value rhsArg = body->getArgument(1);
    Value accArg = body->getArgument(2);
    Operation *root = body->getTerminator()->getOperand(0).getDefiningOp();
    auto add = root ? dyn_cast<arith::AddFOp>(root) : nullptr;
    if (!add)
      return failure();
    Value other = (add.getLhs() == accArg) ? add.getRhs() : add.getLhs();
    auto mul = other.getDefiningOp<arith::MulFOp>();
    if (!mul)
      return failure();
    const bool pair = (mul.getLhs() == lhsArg && mul.getRhs() == rhsArg) ||
                      (mul.getLhs() == rhsArg && mul.getRhs() == lhsArg);
    if (!pair)
      return failure();

    return lowerMatmulTiles(op, rewriter, op.getInputs()[0], op.getInputs()[1],
                            op.getOutputs()[0], transB);
  }
};

} // namespace

void populateMatmulLowering(RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<MatmulLowering>(context);
  patterns.add<GenericMatmulLowering>(context);
}

} // namespace mlir::eclipse
