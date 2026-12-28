#include "LinalgToEclipseCommon.h"
#include "LinalgToEclipsePatterns.h"

#include "eclipse/Dialect/Eclipse/EclipseConstants.h"
#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "runtime/include/eclipse_isa.h"
#include <algorithm>
#include <cstdint>

using namespace mlir;

namespace mlir::eclipse {

namespace {

constexpr int64_t kMatmulUbBudgetBytes = 384 * 1024;
constexpr int64_t kL0ABudgetBytes = ::eclipse_runtime::L0A_SIZE;
constexpr int64_t kL0BBudgetBytes = ::eclipse_runtime::L0B_SIZE;
constexpr int64_t kL0CBudgetBytes = ::eclipse_runtime::L0C_SIZE;

int64_t ceil16(int64_t x) { return ((x + 15) / 16) * 16; }

struct TilePlan {
  int64_t tileN;
  int64_t tileK;
};

/// 根据 L0A/L0B/L0C (各 64KB 分形体积) 和 UB (384KB 预算) 规划 (tileN, tileK)。
TilePlan planMatmulTiles(int64_t M, int64_t N, int64_t K) {
  const int64_t mPad = ceil16(M);
  // L0C is fp32: mPad * nPad * 4 <= 64KB
  int64_t maxNByL0C = (kL0CBudgetBytes / 4) / mPad;
  // With min tileK = 16, L0B is fp16: 16 * nPad * 2 <= 64KB
  int64_t maxNByL0B = (kL0BBudgetBytes / 2) / 16;
  int64_t maxN = std::min({N, maxNByL0C, maxNByL0B});
  int64_t tileN = (maxN >= 16) ? (maxN / 16 * 16) : maxN;
  if (tileN < 1)
    tileN = 1;

  auto fits = [&](int64_t tn, int64_t tk) {
    int64_t nPad = ceil16(tn);
    int64_t kPad = ceil16(tk);
    int64_t aL0 = mPad * kPad * 2;
    int64_t bL0 = kPad * nPad * 2;
    int64_t cL0 = mPad * nPad * 4;
    int64_t ub = (M * tk + tk * tn + M * tn) * 2;
    return aL0 <= kL0ABudgetBytes && bL0 <= kL0BBudgetBytes &&
           cL0 <= kL0CBudgetBytes && ub <= kMatmulUbBudgetBytes;
  };

  int64_t tileK = 16;
  for (int64_t tk = std::min<int64_t>(K, 256); tk >= 16; tk -= 16) {
    if (K % tk == 0 && fits(tileN, tk)) {
      tileK = tk;
      break;
    }
  }
  // Fallback if chosen tileN is still too big for even tk=16 in UB
  while (tileN > 16 && !fits(tileN, tileK))
    tileN -= 16;
  return {tileN, tileK};
}

MemRefType makeMemRefType(MLIRContext *ctx, ArrayRef<int64_t> shape, Type elem,
                          uint32_t space) {
  auto spaceAttr = IntegerAttr::get(IntegerType::get(ctx, 64), space);
  return MemRefType::get(shape, elem, MemRefLayoutAttrInterface(), spaceAttr);
}

LogicalResult emitKBlocks(Location loc, PatternRewriter &rewriter, Value lhsDDR,
                          Value rhsDDR, Value lhsUB, Value rhsUB, Value lhsL0A,
                          Value rhsL0B, Value dstL0C, bool transB,
                          Value lhsBatch, Value rhsBatch, int64_t m, int64_t k,
                          int64_t tileK, int64_t n0, int64_t nCur,
                          bool firstTileAccumulate) {
  auto emitTile = [&](Value ik, bool accumulate) {
    Value rhsTile =
        transB ? makeDdrTile(rewriter, loc, rhsDDR, rhsBatch,
                             rewriter.getIndexAttr(n0), ik, nCur, tileK)
               : makeDdrTile(rewriter, loc, rhsDDR, rhsBatch, ik,
                             rewriter.getIndexAttr(n0), tileK, nCur);
    Value lhsTile = makeDdrTile(rewriter, loc, lhsDDR, lhsBatch,
                                rewriter.getIndexAttr(0), ik, m, tileK);

    DmaLoadOp::create(rewriter, loc, lhsTile, lhsUB);
    DmaLoadOp::create(rewriter, loc, rhsTile, rhsUB);
    SyncOp::create(rewriter, loc);

    MteLoadOp::create(rewriter, loc, lhsUB, lhsL0A,
                      rewriter.getBoolAttr(false));
    MteLoadOp::create(rewriter, loc, rhsUB, rhsL0B,
                      rewriter.getBoolAttr(transB));
    SyncOp::create(rewriter, loc);

    MatmulOp::create(rewriter, loc, lhsL0A, rhsL0B, dstL0C,
                     rewriter.getBoolAttr(accumulate));
    SyncOp::create(rewriter, loc);
  };

  const int64_t kTiles = k / tileK;
  emitTile(arith::ConstantIndexOp::create(rewriter, loc, 0),
           firstTileAccumulate);
  if (kTiles == 1)
    return success();

  Value lb = arith::ConstantIndexOp::create(rewriter, loc, 1);
  Value ub = arith::ConstantIndexOp::create(rewriter, loc, kTiles);
  Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);
  auto forOp = scf::ForOp::create(rewriter, loc, lb, ub, step);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(forOp.getBody());
    Value iv = forOp.getInductionVar();
    Value tkc = arith::ConstantIndexOp::create(rewriter, loc, tileK);
    Value ik = arith::MulIOp::create(rewriter, loc, iv, tkc);
    emitTile(ik, true);
  }
  return success();
}

LogicalResult buildMatmulTiles(Location loc, PatternRewriter &rewriter,
                               Value lhsDDR, Value rhsDDR, Value dstDDR,
                               bool transB, Value lhsBatch, Value rhsBatch,
                               Value dstBatch) {
  auto ctx = rewriter.getContext();
  auto lhsType = mlir::cast<MemRefType>(lhsDDR.getType());
  auto rhsType = mlir::cast<MemRefType>(rhsDDR.getType());
  auto dstType = mlir::cast<MemRefType>(dstDDR.getType());

  auto lhsShape = lhsType.getShape().drop_front(lhsBatch ? 1 : 0);
  auto rhsShape = rhsType.getShape().drop_front(rhsBatch ? 1 : 0);
  const int64_t m = lhsShape[0];
  const int64_t k = lhsShape[1];
  const int64_t n = transB ? rhsShape[0] : rhsShape[1];

  const TilePlan plan = planMatmulTiles(m, n, k);
  const int64_t tileN = plan.tileN;
  const int64_t tileK = plan.tileK;
  if (k % tileK != 0)
    return failure();

  auto lhsUbTy = makeMemRefType(ctx, {m, tileK}, lhsType.getElementType(),
                                UB_MEMORY_SPACE);
  auto lhsL0ATy = makeMemRefType(ctx, {m, tileK}, lhsType.getElementType(),
                                 L0A_MEMORY_SPACE);
  Type f32Ty = Float32Type::get(ctx);

  for (int64_t n0 = 0; n0 < n; n0 += tileN) {
    const int64_t nCur = std::min(tileN, n - n0);
    auto rhsUbShape = transB ? SmallVector<int64_t>{nCur, tileK}
                             : SmallVector<int64_t>{tileK, nCur};
    auto rhsUbTy = makeMemRefType(ctx, rhsUbShape, rhsType.getElementType(),
                                  UB_MEMORY_SPACE);
    auto rhsL0BTy = makeMemRefType(ctx, {tileK, nCur}, rhsType.getElementType(),
                                   L0B_MEMORY_SPACE);
    auto dstL0CTy = makeMemRefType(ctx, {m, nCur}, f32Ty, L0C_MEMORY_SPACE);
    auto dstUbTy = makeMemRefType(ctx, {m, nCur}, dstType.getElementType(),
                                  UB_MEMORY_SPACE);

    Value lhsUB = memref::AllocOp::create(rewriter, loc, lhsUbTy);
    Value rhsUB = memref::AllocOp::create(rewriter, loc, rhsUbTy);
    Value lhsL0A = memref::AllocOp::create(rewriter, loc, lhsL0ATy);
    Value rhsL0B = memref::AllocOp::create(rewriter, loc, rhsL0BTy);
    Value dstL0C = memref::AllocOp::create(rewriter, loc, dstL0CTy);
    Value dstUB = memref::AllocOp::create(rewriter, loc, dstUbTy);

    if (failed(emitKBlocks(loc, rewriter, lhsDDR, rhsDDR, lhsUB, rhsUB, lhsL0A,
                           rhsL0B, dstL0C, transB, lhsBatch, rhsBatch, m, k,
                           tileK, n0, nCur, /*firstTileAccumulate=*/false)))
      return failure();

    FixpipeStoreOp::create(rewriter, loc, dstL0C, dstUB, Value(),
                           rewriter.getBoolAttr(false));
    SyncOp::create(rewriter, loc);

    if (!dstBatch && n0 == 0 && nCur == n) {
      DmaStoreOp::create(rewriter, loc, dstUB, dstDDR);
    } else {
      Value dstTile =
          makeDdrTile(rewriter, loc, dstDDR, dstBatch, rewriter.getIndexAttr(0),
                      rewriter.getIndexAttr(n0), m, nCur);
      DmaStoreOp::create(rewriter, loc, dstUB, dstTile);
    }
    SyncOp::create(rewriter, loc);

    memref::DeallocOp::create(rewriter, loc, dstUB);
    memref::DeallocOp::create(rewriter, loc, dstL0C);
    memref::DeallocOp::create(rewriter, loc, rhsL0B);
    memref::DeallocOp::create(rewriter, loc, lhsL0A);
    memref::DeallocOp::create(rewriter, loc, rhsUB);
    memref::DeallocOp::create(rewriter, loc, lhsUB);
  }
  return success();
}

LogicalResult buildSumOverBatchMatmul(Location loc, PatternRewriter &rewriter,
                                      Value lhsDDR, Value rhsDDR, Value dstDDR,
                                      bool transB) {
  auto ctx = rewriter.getContext();
  auto lhsType = mlir::cast<MemRefType>(lhsDDR.getType());
  auto rhsType = mlir::cast<MemRefType>(rhsDDR.getType());
  auto dstType = mlir::cast<MemRefType>(dstDDR.getType());
  if (lhsType.getRank() != 3 || rhsType.getRank() != 3 ||
      dstType.getRank() != 2)
    return failure();
  if (!lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
      !dstType.hasStaticShape())
    return failure();

  const int64_t batchSize = lhsType.getShape()[0];
  const int64_t m = lhsType.getShape()[1];
  const int64_t k = lhsType.getShape()[2];
  const int64_t n = transB ? rhsType.getShape()[1] : rhsType.getShape()[2];
  if (rhsType.getShape()[0] != batchSize || dstType.getShape()[0] != m ||
      dstType.getShape()[1] != n)
    return failure();

  const TilePlan plan = planMatmulTiles(m, n, k);
  const int64_t tileN = plan.tileN;
  const int64_t tileK = plan.tileK;
  if (k % tileK != 0)
    return failure();

  auto lhsUbTy = makeMemRefType(ctx, {m, tileK}, lhsType.getElementType(),
                                UB_MEMORY_SPACE);
  auto lhsL0ATy = makeMemRefType(ctx, {m, tileK}, lhsType.getElementType(),
                                 L0A_MEMORY_SPACE);
  Type f32Ty = Float32Type::get(ctx);

  for (int64_t n0 = 0; n0 < n; n0 += tileN) {
    const int64_t nCur = std::min(tileN, n - n0);
    auto rhsUbShape = transB ? SmallVector<int64_t>{nCur, tileK}
                             : SmallVector<int64_t>{tileK, nCur};
    auto rhsUbTy = makeMemRefType(ctx, rhsUbShape, rhsType.getElementType(),
                                  UB_MEMORY_SPACE);
    auto rhsL0BTy = makeMemRefType(ctx, {tileK, nCur}, rhsType.getElementType(),
                                   L0B_MEMORY_SPACE);
    auto dstL0CTy = makeMemRefType(ctx, {m, nCur}, f32Ty, L0C_MEMORY_SPACE);
    auto dstUbTy = makeMemRefType(ctx, {m, nCur}, dstType.getElementType(),
                                  UB_MEMORY_SPACE);

    Value lhsUB = memref::AllocOp::create(rewriter, loc, lhsUbTy);
    Value rhsUB = memref::AllocOp::create(rewriter, loc, rhsUbTy);
    Value lhsL0A = memref::AllocOp::create(rewriter, loc, lhsL0ATy);
    Value rhsL0B = memref::AllocOp::create(rewriter, loc, rhsL0BTy);
    Value dstL0C = memref::AllocOp::create(rewriter, loc, dstL0CTy);
    Value dstUB = memref::AllocOp::create(rewriter, loc, dstUbTy);

    if (failed(emitKBlocks(loc, rewriter, lhsDDR, rhsDDR, lhsUB, rhsUB, lhsL0A,
                           rhsL0B, dstL0C, transB,
                           arith::ConstantIndexOp::create(rewriter, loc, 0),
                           arith::ConstantIndexOp::create(rewriter, loc, 0), m,
                           k, tileK, n0, nCur, /*firstTileAccumulate=*/false)))
      return failure();

    if (batchSize > 1) {
      Value lb = arith::ConstantIndexOp::create(rewriter, loc, 1);
      Value ub = arith::ConstantIndexOp::create(rewriter, loc, batchSize);
      Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);
      auto forOp = scf::ForOp::create(rewriter, loc, lb, ub, step);
      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(forOp.getBody());
        Value iv = forOp.getInductionVar();
        if (failed(emitKBlocks(loc, rewriter, lhsDDR, rhsDDR, lhsUB, rhsUB,
                               lhsL0A, rhsL0B, dstL0C, transB, iv, iv, m, k,
                               tileK, n0, nCur, /*firstTileAccumulate=*/true)))
          return failure();
      }
    }

    FixpipeStoreOp::create(rewriter, loc, dstL0C, dstUB, Value(),
                           rewriter.getBoolAttr(false));
    SyncOp::create(rewriter, loc);

    if (n0 == 0 && nCur == n) {
      DmaStoreOp::create(rewriter, loc, dstUB, dstDDR);
    } else {
      Value dstTile =
          makeDdrTile(rewriter, loc, dstDDR, Value(), rewriter.getIndexAttr(0),
                      rewriter.getIndexAttr(n0), m, nCur);
      DmaStoreOp::create(rewriter, loc, dstUB, dstTile);
    }
    SyncOp::create(rewriter, loc);

    memref::DeallocOp::create(rewriter, loc, dstUB);
    memref::DeallocOp::create(rewriter, loc, dstL0C);
    memref::DeallocOp::create(rewriter, loc, rhsL0B);
    memref::DeallocOp::create(rewriter, loc, lhsL0A);
    memref::DeallocOp::create(rewriter, loc, rhsUB);
    memref::DeallocOp::create(rewriter, loc, lhsUB);
  }
  return success();
}

class MatmulLowering : public OpRewritePattern<linalg::MatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = toDDR(rewriter, loc, op.getInputs()[0]);
    Value rhs = toDDR(rewriter, loc, op.getInputs()[1]);
    Value dst = toDDR(rewriter, loc, op.getOutputs()[0]);
    if (failed(buildMatmulTiles(loc, rewriter, lhs, rhs, dst, /*transB=*/false,
                                Value(), Value(), Value())))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

class BatchMatmulLowering : public OpRewritePattern<linalg::BatchMatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BatchMatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 2 || op.getOutputs().size() != 1)
      return failure();
    auto lhsType = mlir::dyn_cast<MemRefType>(op.getInputs()[0].getType());
    auto rhsType = mlir::dyn_cast<MemRefType>(op.getInputs()[1].getType());
    auto dstType = mlir::dyn_cast<MemRefType>(op.getOutputs()[0].getType());
    if (!lhsType || !rhsType || !dstType || lhsType.getRank() != 3 ||
        rhsType.getRank() != 3 || dstType.getRank() != 3 ||
        !lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
        !dstType.hasStaticShape())
      return failure();

    Location loc = op.getLoc();
    Value lhsDDR = toDDR(rewriter, loc, op.getInputs()[0]);
    Value rhsDDR = toDDR(rewriter, loc, op.getInputs()[1]);
    Value dstDDR = toDDR(rewriter, loc, op.getOutputs()[0]);

    const int64_t batchSize = lhsType.getShape()[0];
    Value lb = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value ub = arith::ConstantIndexOp::create(rewriter, loc, batchSize);
    Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);
    auto forOp = scf::ForOp::create(rewriter, loc, lb, ub, step);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(forOp.getBody());
      Value iv = forOp.getInductionVar();
      if (failed(buildMatmulTiles(loc, rewriter, lhsDDR, rhsDDR, dstDDR,
                                  /*transB=*/false, iv, iv, iv)))
        return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }
};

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
    if (maps[2].getNumResults() != 2 || maps[2].getResult(0) != d0 ||
        maps[2].getResult(1) != d2)
      return failure();
    if (maps[0].getNumResults() != 2 || maps[0].getResult(0) != d0 ||
        maps[0].getResult(1) != d1)
      return failure();
    bool transB = false;
    if (maps[1].getNumResults() == 2 && maps[1].getResult(0) == d1 &&
        maps[1].getResult(1) == d2)
      transB = false;
    else if (maps[1].getNumResults() == 2 && maps[1].getResult(0) == d2 &&
             maps[1].getResult(1) == d1)
      transB = true;
    else
      return failure();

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

    Location loc = op.getLoc();
    Value lhs = toDDR(rewriter, loc, op.getInputs()[0]);
    Value rhs = toDDR(rewriter, loc, op.getInputs()[1]);
    Value dst = toDDR(rewriter, loc, op.getOutputs()[0]);
    if (failed(buildMatmulTiles(loc, rewriter, lhs, rhs, dst, transB, Value(),
                                Value(), Value())))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

class BatchedGenericMatmulLowering
    : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 2 || op.getOutputs().size() != 1)
      return failure();
    auto iterators = op.getIteratorTypesArray();
    if (iterators.size() != 4 ||
        iterators[0] != utils::IteratorType::parallel ||
        iterators[1] != utils::IteratorType::parallel ||
        iterators[2] != utils::IteratorType::parallel ||
        iterators[3] != utils::IteratorType::reduction)
      return failure();
    auto maps = op.getIndexingMapsArray();
    if (maps.size() != 3)
      return failure();
    auto ctx = op.getContext();
    AffineExpr d0 = getAffineDimExpr(0, ctx);
    AffineExpr d1 = getAffineDimExpr(1, ctx);
    AffineExpr d2 = getAffineDimExpr(2, ctx);
    AffineExpr d3 = getAffineDimExpr(3, ctx);

    bool lhsBatched = false;
    if (maps[0].getNumResults() == 3 && maps[0].getResult(0) == d0 &&
        maps[0].getResult(1) == d1 && maps[0].getResult(2) == d3)
      lhsBatched = true;
    else if (maps[0].getNumResults() == 2 && maps[0].getResult(0) == d1 &&
             maps[0].getResult(1) == d3)
      lhsBatched = false;
    else
      return failure();
    if (maps[2].getNumResults() != 3 || maps[2].getResult(0) != d0 ||
        maps[2].getResult(1) != d1 || maps[2].getResult(2) != d2)
      return failure();

    AffineExpr rhsBatch = maps[1].getResult(0);
    int64_t group = 1;
    bool hasFloor = false;
    if (auto bin = dyn_cast<AffineBinaryOpExpr>(rhsBatch)) {
      if (bin.getKind() == AffineExprKind::FloorDiv) {
        auto cst = dyn_cast<AffineConstantExpr>(bin.getRHS());
        auto dim = dyn_cast<AffineDimExpr>(bin.getLHS());
        if (!cst || !dim || dim.getPosition() != 0 || cst.getValue() <= 0)
          return failure();
        group = cst.getValue();
        hasFloor = true;
      } else {
        return failure();
      }
    } else if (rhsBatch != d0) {
      return failure();
    }

    bool transB = false;
    if (maps[1].getNumResults() != 3)
      return failure();
    if (maps[1].getResult(1) == d3 && maps[1].getResult(2) == d2)
      transB = false;
    else if (maps[1].getResult(1) == d2 && maps[1].getResult(2) == d3)
      transB = true;
    else
      return failure();

    auto lhsType = mlir::dyn_cast<MemRefType>(op.getInputs()[0].getType());
    auto rhsType = mlir::dyn_cast<MemRefType>(op.getInputs()[1].getType());
    auto dstType = mlir::dyn_cast<MemRefType>(op.getOutputs()[0].getType());
    if (!lhsType || !rhsType || !dstType ||
        lhsType.getRank() != (lhsBatched ? 3 : 2) || rhsType.getRank() != 3 ||
        dstType.getRank() != 3 || !lhsType.hasStaticShape() ||
        !rhsType.hasStaticShape() || !dstType.hasStaticShape())
      return failure();
    const int64_t batchSize = dstType.getShape()[0];
    if (rhsType.getShape()[0] != batchSize / group)
      return failure();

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

    Location loc = op.getLoc();
    Value lhsDDR = toDDR(rewriter, loc, op.getInputs()[0]);
    Value rhsDDR = toDDR(rewriter, loc, op.getInputs()[1]);
    Value dstDDR = toDDR(rewriter, loc, op.getOutputs()[0]);

    Value lb = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value ub = arith::ConstantIndexOp::create(rewriter, loc, batchSize);
    Value step = arith::ConstantIndexOp::create(rewriter, loc, 1);
    auto forOp = scf::ForOp::create(rewriter, loc, lb, ub, step);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(forOp.getBody());
      Value iv = forOp.getInductionVar();
      Value rhsBatchVal = iv;
      if (hasFloor) {
        Value g = arith::ConstantIndexOp::create(rewriter, loc, group);
        rhsBatchVal = arith::FloorDivSIOp::create(rewriter, loc, iv, g);
      }
      if (failed(buildMatmulTiles(loc, rewriter, lhsDDR, rhsDDR, dstDDR, transB,
                                  lhsBatched ? iv : Value(), rhsBatchVal, iv)))
        return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }
};

class MatmulSumOverBatchLowering : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 2 || op.getOutputs().size() != 1)
      return failure();
    auto iterators = op.getIteratorTypesArray();
    if (iterators.size() != 4 ||
        iterators[0] != utils::IteratorType::reduction ||
        iterators[1] != utils::IteratorType::parallel ||
        iterators[2] != utils::IteratorType::parallel ||
        iterators[3] != utils::IteratorType::reduction)
      return failure();
    auto maps = op.getIndexingMapsArray();
    if (maps.size() != 3)
      return failure();
    auto ctx = op.getContext();
    AffineExpr d0 = getAffineDimExpr(0, ctx);
    AffineExpr d1 = getAffineDimExpr(1, ctx);
    AffineExpr d2 = getAffineDimExpr(2, ctx);
    AffineExpr d3 = getAffineDimExpr(3, ctx);
    if (maps[0].getNumResults() != 3 || maps[0].getResult(0) != d0 ||
        maps[0].getResult(1) != d1 || maps[0].getResult(2) != d3)
      return failure();
    if (maps[1].getNumResults() != 3 || maps[1].getResult(0) != d0)
      return failure();
    bool transB = false;
    if (maps[1].getResult(1) == d3 && maps[1].getResult(2) == d2)
      transB = false;
    else if (maps[1].getResult(1) == d2 && maps[1].getResult(2) == d3)
      transB = true;
    else
      return failure();
    if (maps[2].getNumResults() != 2 || maps[2].getResult(0) != d1 ||
        maps[2].getResult(1) != d2)
      return failure();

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

    Location loc = op.getLoc();
    Value lhsDDR = toDDR(rewriter, loc, op.getInputs()[0]);
    Value rhsDDR = toDDR(rewriter, loc, op.getInputs()[1]);
    Value dstDDR = toDDR(rewriter, loc, op.getOutputs()[0]);
    if (failed(buildSumOverBatchMatmul(loc, rewriter, lhsDDR, rhsDDR, dstDDR,
                                       transB)))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateMatmulLowering(RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<MatmulLowering>(context);
  patterns.add<BatchMatmulLowering>(context);
  patterns.add<GenericMatmulLowering>(context);
  patterns.add<BatchedGenericMatmulLowering>(context);
  patterns.add<MatmulSumOverBatchLowering>(context);
}

} // namespace mlir::eclipse
