#include "LinalgToEclipseCommon.h"
#include "LinalgToEclipsePatterns.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include <optional>

using namespace mlir;

namespace mlir::eclipse {

namespace {

/// 把 src/dst 的 DDR 视图各搬一块进 SRAM，跑一条带 kind 的 REDUCE，再搬回。
/// replacement 是原 op 结果的替代值（具名 op 有结果；generic 归约后一般没有）。
/// idx 只有 argmax 用：它在 SRAM 里由 REDUCE 直接写，不经过 DDR->SRAM 的搬运。
LogicalResult lowerReduce(Operation *op, PatternRewriter &rewriter, Value src,
                          Value dst, ReduceKind kind, Value replacement,
                          Value idx = Value()) {
  Location loc = op->getLoc();

  Value srcDDR = toDDR(rewriter, loc, src);
  Value dstDDR = toDDR(rewriter, loc, dst);

  auto srcType = mlir::cast<MemRefType>(src.getType());
  auto dstType = mlir::cast<MemRefType>(dst.getType());
  auto srcTileType =
      MemRefType::get(srcType.getShape(), srcType.getElementType());
  auto dstTileType =
      MemRefType::get(dstType.getShape(), dstType.getElementType());

  Value srcSram = memref::AllocOp::create(rewriter, loc, srcTileType);
  Value dstSram = memref::AllocOp::create(rewriter, loc, dstTileType);

  Value idxSram;
  Value idxDDR;
  if (idx) {
    auto idxType = mlir::cast<MemRefType>(idx.getType());
    auto idxTileType =
        MemRefType::get(idxType.getShape(), idxType.getElementType());
    idxSram = memref::AllocOp::create(rewriter, loc, idxTileType);
    idxDDR = toDDR(rewriter, loc, idx);
  }

  DmaLoadOp::create(rewriter, loc, srcDDR, srcSram);
  SyncOp::create(rewriter, loc);

  auto kindAttr = ReduceKindAttr::get(rewriter.getContext(), kind);
  ReduceOp::create(rewriter, loc, srcSram, dstSram, idxSram, kindAttr);

  SyncOp::create(rewriter, loc);
  DmaStoreOp::create(rewriter, loc, dstSram, dstDDR);
  if (idx) {
    DmaStoreOp::create(rewriter, loc, idxSram, idxDDR);
    memref::DeallocOp::create(rewriter, loc, idxSram);
  }
  SyncOp::create(rewriter, loc);

  memref::DeallocOp::create(rewriter, loc, dstSram);
  memref::DeallocOp::create(rewriter, loc, srcSram);

  if (op->getNumResults() == 0)
    rewriter.eraseOp(op);
  else
    rewriter.replaceOp(op, replacement);
  return success();
}

/// 2D 的归约本体：srcDDR/dstDDR 已经是 DDR 视图（[rows,cols] / [rows,1]）。
LogicalResult lowerReduceDdr(Location loc, PatternRewriter &rewriter, Value srcDDR,
                             Value dstDDR, ReduceKind kind) {
  auto srcType = mlir::cast<MemRefType>(srcDDR.getType());
  auto dstType = mlir::cast<MemRefType>(dstDDR.getType());
  auto srcTileType = MemRefType::get(srcType.getShape(), srcType.getElementType());
  auto dstTileType = MemRefType::get(dstType.getShape(), dstType.getElementType());

  Value srcSram = memref::AllocOp::create(rewriter, loc, srcTileType);
  Value dstSram = memref::AllocOp::create(rewriter, loc, dstTileType);

  DmaLoadOp::create(rewriter, loc, srcDDR, srcSram);
  SyncOp::create(rewriter, loc);
  ReduceOp::create(rewriter, loc, srcSram, dstSram, Value(),
                   ReduceKindAttr::get(rewriter.getContext(), kind));
  SyncOp::create(rewriter, loc);
  DmaStoreOp::create(rewriter, loc, dstSram, dstDDR);
  SyncOp::create(rewriter, loc);

  memref::DeallocOp::create(rewriter, loc, dstSram);
  memref::DeallocOp::create(rewriter, loc, srcSram);
  return success();
}

/// 从 combiner body 认 kind。in 是输入元素，out 是累加器。
std::optional<ReduceKind> matchReduceBody(Block *body, Value in, Value out) {
  Operation *root = body->getTerminator()->getOperand(0).getDefiningOp();
  if (!root)
    return std::nullopt;

  if (auto add = dyn_cast<arith::AddFOp>(root)) {
    // out + in        -> SUM
    // out + (in * in) -> SQUARE_SUM（平方折进归约输入端）
    if (add.getLhs() != out && add.getRhs() != out)
      return std::nullopt;
    Value other = (add.getLhs() == out) ? add.getRhs() : add.getLhs();
    if (other == in)
      return ReduceKind::SUM;
    if (auto mul = other.getDefiningOp<arith::MulFOp>())
      if (mul.getLhs() == in && mul.getRhs() == in)
        return ReduceKind::SQUARE_SUM;
    return std::nullopt;
  }

  if (isa<arith::MaximumFOp, arith::MaxNumFOp>(root)) {
    const bool pair =
        (root->getOperand(0) == in && root->getOperand(1) == out) ||
        (root->getOperand(0) == out && root->getOperand(1) == in);
    if (pair)
      return ReduceKind::MAX;
  }

  return std::nullopt;
}

/// argmax 在 linalg 里没有标准 op，只能从 combiner body 的形状认。约定写法：
///   ^bb0(%in, %val, %idx):
///     %pos = linalg.index 1 : index          (归约维)
///     %gt  = cmpf ogt, %in, %val
///     yield select(%gt, %in, %val), select(%gt, index_cast(%pos), %idx)
/// 值和索引共用同一个比较条件，所以"谁赢"是同一个决定。
bool isReductionIndex(Value v) {
  auto cast = v.getDefiningOp<arith::IndexCastOp>();
  if (!cast)
    return false;
  auto indexOp = cast.getIn().getDefiningOp<linalg::IndexOp>();
  return indexOp && indexOp.getDim() == 1;
}

bool matchArgmaxBody(Block *body, Value &in, Value &val, Value &idx) {
  if (body->getNumArguments() != 3)
    return false;
  in = body->getArgument(0);
  val = body->getArgument(1);
  idx = body->getArgument(2);

  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield->getNumOperands() != 2)
    return false;

  auto selVal = yield.getOperand(0).getDefiningOp<arith::SelectOp>();
  auto selIdx = yield.getOperand(1).getDefiningOp<arith::SelectOp>();
  if (!selVal || !selIdx || selVal.getCondition() != selIdx.getCondition())
    return false;

  auto cmp = selVal.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpFPredicate::OGT)
    return false;

  // cmpf 的操作数要么是 (in, val)，要么是 (val, in)，两种都认；
  // 但 select 必须跟着条件一致地选出赢家。
  const bool inIsLhs = cmp.getLhs() == in && cmp.getRhs() == val;
  const bool inIsRhs = cmp.getLhs() == val && cmp.getRhs() == in;
  if (!inIsLhs && !inIsRhs)
    return false;

  Value winner = inIsLhs ? in : val;
  Value loser = inIsLhs ? val : in;
  if (selVal.getTrueValue() != winner || selVal.getFalseValue() != loser)
    return false;

  if (inIsLhs)
    return isReductionIndex(selIdx.getTrueValue()) &&
           selIdx.getFalseValue() == idx;
  return selIdx.getTrueValue() == idx &&
         isReductionIndex(selIdx.getFalseValue());
}

/// linalg.generic 写的 rowwise 归约：
///   indexing_maps = [(d0,d1)->(d0,d1), (d0,d1)->(d0,0)]
///   iterator_types = ["parallel", "reduction"]
/// 输出就是 [rows, 1]，和 ISA 的 REDUCE 一一对应。
/// init 只用来定输出缓冲，ISA 的 REDUCE 从第一个元素起归约，不看 init 的内容。
class GenericReduceLowering : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 1)
      return failure();

    auto iterators = op.getIteratorTypesArray();
    if (iterators.size() != 2 ||
        iterators[0] != utils::IteratorType::parallel ||
        iterators[1] != utils::IteratorType::reduction)
      return failure();

    auto maps = op.getIndexingMapsArray();
    if (maps.size() != op.getInputs().size() + op.getOutputs().size())
      return failure();
    if (maps[0] != AffineMap::getMultiDimIdentityMap(2, op.getContext()))
      return failure();
    // 每个输出都必须是 [rows, 1]：第二个下标恒为常量 0
    for (AffineMap map : llvm::drop_begin(maps)) {
      if (map.getNumResults() != 2)
        return failure();
      auto zero = dyn_cast<AffineConstantExpr>(map.getResult(1));
      if (!zero || zero.getValue() != 0)
        return failure();
    }

    Block *body = op.getBody();
    Value in, val, idx;
    if (op.getOutputs().size() == 2 && matchArgmaxBody(body, in, val, idx)) {
      auto idxType =
          mlir::cast<MemRefType>(op.getOutputs()[1].getType()).getElementType();
      if (!idxType.isInteger(32))
        return failure();
      return lowerReduce(op, rewriter, op.getInputs()[0], op.getOutputs()[0],
                         ReduceKind::ARGMAX, op.getOutputs()[0],
                         op.getOutputs()[1]);
    }

    if (op.getOutputs().size() != 1)
      return failure();

    std::optional<ReduceKind> kind =
        matchReduceBody(body, body->getArgument(0), body->getArgument(1));
    if (!kind)
      return failure();

    return lowerReduce(op, rewriter, op.getInputs()[0], op.getOutputs()[0],
                       *kind, op.getOutputs()[0]);
  }
};

/// linalg.reduce 具名 op：输出是 rank-1 的 [rows]，摊成 [rows,1] 再走同一条路。
/// 两者字节布局相同，摊形状只是让 dst 满足 REDUCE 的 [rows,1] 约定。
class NamedReduceLowering : public OpRewritePattern<linalg::ReduceOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 1 || op.getInits().size() != 1)
      return failure();

    auto dims = op.getDimensions();
    if (dims.size() != 1 || dims[0] != 1)
      return failure();

    auto srcType = mlir::dyn_cast<MemRefType>(op.getInputs()[0].getType());
    auto initType = mlir::dyn_cast<MemRefType>(op.getInits()[0].getType());
    if (!srcType || !initType)
      return failure();
    if (!srcType.hasStaticShape() || !initType.hasStaticShape())
      return failure();
    if (srcType.getRank() != 2 || initType.getRank() != 1)
      return failure();
    if (initType.getShape()[0] != srcType.getShape()[0])
      return failure();

    Block *body = &op.getCombiner().front();
    std::optional<ReduceKind> kind =
        matchReduceBody(body, body->getArgument(0), body->getArgument(1));
    if (!kind)
      return failure();

    Location loc = op->getLoc();
    auto expandedType =
        MemRefType::get({initType.getShape()[0], 1}, initType.getElementType(),
                        AffineMap(), initType.getMemorySpace());
    SmallVector<ReassociationIndices, 1> reassociation = {{0, 1}};
    Value dst2d = memref::ExpandShapeOp::create(
        rewriter, loc, expandedType, op.getInits()[0], reassociation);

    return lowerReduce(op, rewriter, op.getInputs()[0], dst2d, *kind,
                       op.getInits()[0]);
  }
};

/// 3D 归约：[B,M,N] -> [B,M,1]，逐 batch 发一条 REDUCE（每 batch 一个 head）。
///   iterators = [parallel(batch), parallel, reduction]
///   maps      = [(d0,d1,d2)->(d0,d1,d2), (d0,d1,d2)->(d0,d1,0)]
class BatchedReduceLowering : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 1 || op.getOutputs().size() != 1)
      return failure();

    auto iterators = op.getIteratorTypesArray();
    if (iterators.size() != 3 ||
        iterators[0] != utils::IteratorType::parallel ||
        iterators[1] != utils::IteratorType::parallel ||
        iterators[2] != utils::IteratorType::reduction)
      return failure();

    auto maps = op.getIndexingMapsArray();
    if (maps.size() != 2)
      return failure();
    auto ctx = op.getContext();
    AffineExpr d0 = getAffineDimExpr(0, ctx);
    AffineExpr d1 = getAffineDimExpr(1, ctx);
    AffineExpr d2 = getAffineDimExpr(2, ctx);
    if (maps[0].getNumResults() != 3 || maps[0].getResult(0) != d0 ||
        maps[0].getResult(1) != d1 || maps[0].getResult(2) != d2)
      return failure();
    if (maps[1].getNumResults() != 3 || maps[1].getResult(0) != d0 ||
        maps[1].getResult(1) != d1)
      return failure();
    auto zero = dyn_cast<AffineConstantExpr>(maps[1].getResult(2));
    if (!zero || zero.getValue() != 0)
      return failure();

    auto srcType = mlir::dyn_cast<MemRefType>(op.getInputs()[0].getType());
    auto dstType = mlir::dyn_cast<MemRefType>(op.getOutputs()[0].getType());
    if (!srcType || !dstType || srcType.getRank() != 3 ||
        dstType.getRank() != 3)
      return failure();
    if (!srcType.hasStaticShape() || !dstType.hasStaticShape())
      return failure();

    Block *body = op.getBody();
    std::optional<ReduceKind> kind =
        matchReduceBody(body, body->getArgument(0), body->getArgument(1));
    if (!kind)
      return failure();

    Location loc = op.getLoc();
    Value srcDDR = toDDR(rewriter, loc, op.getInputs()[0]);
    Value dstDDR = toDDR(rewriter, loc, op.getOutputs()[0]);
    const int64_t batch = srcType.getShape()[0];
    const int64_t rows = srcType.getShape()[1];
    const int64_t cols = srcType.getShape()[2];

    for (int64_t b = 0; b < batch; ++b) {
      Value bIdx = arith::ConstantIndexOp::create(rewriter, loc, b);
      Value srcTile = makeDdrTile(rewriter, loc, srcDDR, bIdx,
                                  rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(0), rows, cols);
      Value dstTile = makeDdrTile(rewriter, loc, dstDDR, bIdx,
                                  rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(0), rows, 1);
      if (failed(lowerReduceDdr(loc, rewriter, srcTile, dstTile, *kind)))
        return failure();
    }

    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateReduceLowering(RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<GenericReduceLowering>(context);
  patterns.add<NamedReduceLowering>(context);
  patterns.add<BatchedReduceLowering>(context);
}

} // namespace mlir::eclipse
