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

/// SRAM 里留给 matmul 三块 tile 的预算（512KB 的 3/4，留一点给链上其它 buffer）。
constexpr int64_t kMatmulSramBudgetBytes = 384 * 1024;

struct TilePlan {
  int64_t tileN;
  int64_t tileK;
};

/// 定 (tileN, tileK)：
///   1) tileK 取最小 16，把 tileN 放到最大（N 越细，feature 被重读的次数越多）；
///   2) 在这个 tileN 下把 tileK 尽量放大（跨块累加次数和描述符数量都少）；
///   3) tileK 必须整除 K（现在的 K 分解不支持尾块）。
TilePlan planMatmulTiles(int64_t M, int64_t N, int64_t K, int64_t elemBytes) {
  const int64_t budget = kMatmulSramBudgetBytes / elemBytes;
  const int64_t minTileK = 16;
  auto fits = [&](int64_t tn, int64_t tk) {
    return M * tn + M * tk + tk * tn <= budget;
  };

  int64_t maxTileN = (budget - M * minTileK) / (M + minTileK);
  int64_t tileN = std::min(N, maxTileN / 16 * 16);
  if (tileN < 1)
    tileN = 1;

  int64_t tileK = minTileK;
  for (int64_t tk = std::min<int64_t>(K, 1024); tk >= minTileK; tk -= 16) {
    if (K % tk != 0 || !fits(tileN, tk))
      continue;
    tileK = tk;
    break;
  }
  return {tileN, tileK};
}

/// 往 dstSram 里做一组 K 块 matmul：首块 acc = firstTileAccumulate，后续 acc=true。
/// lhsSram/rhsSram 由调用方分配（sum-over-batch 要在多个 batch 间复用）。
LogicalResult emitKBlocks(Location loc, PatternRewriter &rewriter, Value lhsDDR,
                          Value rhsDDR, Value lhsSram, Value rhsSram,
                          Value dstSram, bool transB, Value lhsBatch,
                          Value rhsBatch, int64_t m, int64_t k, int64_t tileK,
                          int64_t n0, int64_t nCur, bool firstTileAccumulate) {
  auto emitTile = [&](Value ik, bool accumulate) {
    // rhs 按 [K,N] 存时 tile 是 (ik, n0) 大小 (tileK, nCur)；
    // 按 [N,K] 存（transB）时是 (n0, ik) 大小 (nCur, tileK)
    Value rhsTile =
        transB ? makeDdrTile(rewriter, loc, rhsDDR, rhsBatch,
                             rewriter.getIndexAttr(n0), ik, nCur, tileK)
               : makeDdrTile(rewriter, loc, rhsDDR, rhsBatch, ik,
                             rewriter.getIndexAttr(n0), tileK, nCur);
    Value lhsTile = makeDdrTile(rewriter, loc, lhsDDR, lhsBatch,
                                rewriter.getIndexAttr(0), ik, m, tileK);

    DmaLoadOp::create(rewriter, loc, lhsTile, lhsSram);
    DmaLoadOp::create(rewriter, loc, rhsTile, rhsSram);
    SyncOp::create(rewriter, loc);

    MatmulOp::create(rewriter, loc, lhsSram, rhsSram, dstSram,
                     rewriter.getBoolAttr(accumulate),
                     rewriter.getBoolAttr(false),
                     rewriter.getBoolAttr(transB));
    SyncOp::create(rewriter, loc);
  };

  const int64_t kTiles = k / tileK;
  if (kTiles == 1) {
    emitTile(arith::ConstantIndexOp::create(rewriter, loc, 0),
             firstTileAccumulate);
    return success();
  }
  emitTile(arith::ConstantIndexOp::create(rewriter, loc, 0),
           firstTileAccumulate);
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

/// lhs [M,K]，rhs 按 transB 取 [K,N] 或 [N,K]，dst [M,N]。
/// K 按 tileK 切成 scf.for，首块 acc=false 其余 acc=true，dst tile 驻留 SRAM。
/// batch 非空时对应 root 是 3D（[B, ...]）；三个操作数的 batch 可以各自为空（广播）。
LogicalResult buildMatmulTiles(Location loc, PatternRewriter &rewriter,
                               Value lhsDDR, Value rhsDDR, Value dstDDR,
                               bool transB, Value lhsBatch, Value rhsBatch,
                               Value dstBatch) {
  auto lhsType = mlir::cast<MemRefType>(lhsDDR.getType());
  auto rhsType = mlir::cast<MemRefType>(rhsDDR.getType());
  auto dstType = mlir::cast<MemRefType>(dstDDR.getType());

  auto lhsShape = lhsType.getShape().drop_front(lhsBatch ? 1 : 0);
  auto rhsShape = rhsType.getShape().drop_front(rhsBatch ? 1 : 0);
  auto dstShape = dstType.getShape().drop_front(dstBatch ? 1 : 0);

  const int64_t m = lhsShape[0];
  const int64_t k = lhsShape[1];
  const int64_t n = transB ? rhsShape[0] : rhsShape[1];
  const int64_t elemBytes = lhsType.getElementTypeBitWidth() / 8;

  const TilePlan plan = planMatmulTiles(m, n, k, elemBytes);
  const int64_t tileN = plan.tileN;
  const int64_t tileK = plan.tileK;
  if (k % tileK != 0)
    return failure();

  auto lhsTileType = MemRefType::get({m, tileK}, lhsType.getElementType());

  for (int64_t n0 = 0; n0 < n; n0 += tileN) {
    const int64_t nCur = std::min(tileN, n - n0);
    auto rhsTileType =
        transB ? MemRefType::get({nCur, tileK}, rhsType.getElementType())
               : MemRefType::get({tileK, nCur}, rhsType.getElementType());
    auto dstTileType = MemRefType::get({m, nCur}, dstType.getElementType());

    Value lhsSram = memref::AllocOp::create(rewriter, loc, lhsTileType);
    Value rhsSram = memref::AllocOp::create(rewriter, loc, rhsTileType);
    Value dstSram = memref::AllocOp::create(rewriter, loc, dstTileType);

    if (failed(emitKBlocks(loc, rewriter, lhsDDR, rhsDDR, lhsSram, rhsSram,
                           dstSram, transB, lhsBatch, rhsBatch, m, k, tileK, n0,
                           nCur, /*firstTileAccumulate=*/false)))
      return failure();

    // 整块 store 走原路径（subview 会让 elide-copies 认不出 store→load 的往返）
    if (!dstBatch && n0 == 0 && nCur == n) {
      DmaStoreOp::create(rewriter, loc, dstSram, dstDDR);
    } else {
      Value dstTile = makeDdrTile(rewriter, loc, dstDDR, dstBatch,
                                  rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(n0), m, nCur);
      DmaStoreOp::create(rewriter, loc, dstSram, dstTile);
    }
    SyncOp::create(rewriter, loc);

    memref::DeallocOp::create(rewriter, loc, dstSram);
    memref::DeallocOp::create(rewriter, loc, rhsSram);
    memref::DeallocOp::create(rewriter, loc, lhsSram);
  }

  return success();
}

/// Σ_batch lhs[batch] @ rhs[batch] → 2D dst（o_proj：Σ_h O_h @ Wo_h）。
/// 同一块 dst SRAM 贯穿所有 batch，最后 store 一次；只有全局第一块 acc=false。
LogicalResult buildSumOverBatchMatmul(Location loc, PatternRewriter &rewriter,
                                      Value lhsDDR, Value rhsDDR, Value dstDDR,
                                      bool transB) {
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
  const int64_t elemBytes = lhsType.getElementTypeBitWidth() / 8;
  if (rhsType.getShape()[0] != batchSize)
    return failure();
  if (dstType.getShape()[0] != m || dstType.getShape()[1] != n)
    return failure();

  const TilePlan plan = planMatmulTiles(m, n, k, elemBytes);
  const int64_t tileN = plan.tileN;
  const int64_t tileK = plan.tileK;
  if (k % tileK != 0)
    return failure();

  auto lhsTileType = MemRefType::get({m, tileK}, lhsType.getElementType());

  for (int64_t n0 = 0; n0 < n; n0 += tileN) {
    const int64_t nCur = std::min(tileN, n - n0);
    auto rhsTileType =
        transB ? MemRefType::get({nCur, tileK}, rhsType.getElementType())
               : MemRefType::get({tileK, nCur}, rhsType.getElementType());
    auto dstTileType = MemRefType::get({m, nCur}, dstType.getElementType());

    Value lhsSram = memref::AllocOp::create(rewriter, loc, lhsTileType);
    Value rhsSram = memref::AllocOp::create(rewriter, loc, rhsTileType);
    Value dstSram = memref::AllocOp::create(rewriter, loc, dstTileType);

    // batch 0：全局第一块 acc=false
    if (failed(emitKBlocks(loc, rewriter, lhsDDR, rhsDDR, lhsSram, rhsSram,
                           dstSram, transB,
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
        if (failed(emitKBlocks(loc, rewriter, lhsDDR, rhsDDR, lhsSram, rhsSram,
                               dstSram, transB, iv, iv, m, k, tileK, n0, nCur,
                               /*firstTileAccumulate=*/true)))
          return failure();
      }
    }

    if (n0 == 0 && nCur == n) {
      DmaStoreOp::create(rewriter, loc, dstSram, dstDDR);
    } else {
      Value dstTile = makeDdrTile(rewriter, loc, dstDDR, Value(),
                                  rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(n0), m, nCur);
      DmaStoreOp::create(rewriter, loc, dstSram, dstTile);
    }
    SyncOp::create(rewriter, loc);
    memref::DeallocOp::create(rewriter, loc, dstSram);
    memref::DeallocOp::create(rewriter, loc, rhsSram);
    memref::DeallocOp::create(rewriter, loc, lhsSram);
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

/// linalg.batch_matmul：ISA 没有 batch，逐个 batch 发一遍 MATMUL（K 分块照旧）。
/// batch 维在外层 scf.for，每个 batch 把 3D DDR 视图切成 2D rank-reduced subview。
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
    if (!lhsType || !rhsType || !dstType)
      return failure();
    if (lhsType.getRank() != 3 || rhsType.getRank() != 3 || dstType.getRank() != 3)
      return failure();
    if (!lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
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

    if (maps[2].getNumResults() != 2 || maps[2].getResult(0) != d0 ||
        maps[2].getResult(1) != d2)
      return failure();

    if (maps[0].getNumResults() != 2 || maps[0].getResult(0) != d0 ||
        maps[0].getResult(1) != d1)
      return failure();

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

/// 多头 attention 用的 batched matmul：batch 维 + 可选的 GQA 广播。
///   iterators = [parallel(batch), parallel(M), parallel(N), reduction(K)]
///   maps      = [(d0,d1,d2,d3)->(d0,d1,d3),
///                (d0,d1,d2,d3)->(d0 // g, d2, d3)（QK^T：K 按 [kv,n,k] 存，transB）
///             或 (d0,d1,d2,d3)->(d0 // g, d3, d2)（PV：V 按 [kv,k,n] 存），
///                (d0,d1,d2,d3)->(d0,d1,d2)]
/// g = Q 头数 / KV 头数（Qwen 是 14/2 = 7）。g=1 时退化成普通 batch matmul。
class BatchedGenericMatmulLowering : public OpRewritePattern<linalg::GenericOp> {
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

    // lhs 可以带 batch 维（d0,d1,d3），也可以不带（d1,d3）——投影时所有 head 共用同一份 x
    bool lhsBatched = false;
    if (maps[0].getNumResults() == 3 && maps[0].getResult(0) == d0 &&
        maps[0].getResult(1) == d1 && maps[0].getResult(2) == d3) {
      lhsBatched = true;
    } else if (maps[0].getNumResults() == 2 && maps[0].getResult(0) == d1 &&
               maps[0].getResult(1) == d3) {
      lhsBatched = false;
    } else {
      return failure();
    }
    if (maps[2].getNumResults() != 3 || maps[2].getResult(0) != d0 ||
        maps[2].getResult(1) != d1 || maps[2].getResult(2) != d2)
      return failure();

    // rhs 的 batch 维：d0，或者 d0 floordiv g（GQA 广播）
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

    // rhs 是 [K,N] 布局（下标 (d3,d2)）→ 不转置；[N,K] 布局（下标 (d2,d3)）→ transB。
    bool transB = false;
    if (maps[1].getNumResults() != 3)
      return failure();
    if (maps[1].getResult(1) == d3 && maps[1].getResult(2) == d2) {
      transB = false;
    } else if (maps[1].getResult(1) == d2 && maps[1].getResult(2) == d3) {
      transB = true;
    } else {
      return failure();
    }

    auto lhsType = mlir::dyn_cast<MemRefType>(op.getInputs()[0].getType());
    auto rhsType = mlir::dyn_cast<MemRefType>(op.getInputs()[1].getType());
    auto dstType = mlir::dyn_cast<MemRefType>(op.getOutputs()[0].getType());
    if (!lhsType || !rhsType || !dstType)
      return failure();
    if (lhsType.getRank() != (lhsBatched ? 3 : 2) || rhsType.getRank() != 3 ||
        dstType.getRank() != 3)
      return failure();
    if (!lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
        !dstType.hasStaticShape())
      return failure();
    const int64_t batchSize = dstType.getShape()[0];
    if (dstType.getShape()[0] != batchSize)
      return failure();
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
      Value rhsBatch = iv;
      if (hasFloor) {
        Value g = arith::ConstantIndexOp::create(rewriter, loc, group);
        rhsBatch = arith::FloorDivSIOp::create(rewriter, loc, iv, g);
      }
      if (failed(buildMatmulTiles(loc, rewriter, lhsDDR, rhsDDR, dstDDR, transB,
                                  lhsBatched ? iv : Value(), rhsBatch, iv)))
        return failure();
    }

    rewriter.eraseOp(op);
    return success();
  }
};

/// 跨 batch 求和的 matmul：Σ_head lhs[head] @ rhs[head]（o_proj 用）。
///   iterators = [reduction(batch), parallel(M), parallel(N), reduction(K)]
///   maps      = [(d0,d1,d2,d3)->(d0,d1,d3), (d0,d1,d2,d3)->(d0,d3,d2), (d0,d1,d2,d3)->(d1,d2)]
/// 输出是 2D（batch 维被归约掉）。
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
    if (maps[1].getResult(1) == d3 && maps[1].getResult(2) == d2) {
      transB = false;
    } else if (maps[1].getResult(1) == d2 && maps[1].getResult(2) == d3) {
      transB = true;
    } else {
      return failure();
    }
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
