#include "LinalgToEclipseCommon.h"
#include "LinalgToEclipsePatterns.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include <algorithm>
#include <cstdint>
#include <optional>

using namespace mlir;

namespace mlir::eclipse {

namespace {

enum class UnaryKind { RELU, EXP, RSQRT, SILU };

// UB budget for decomposed fp32 SILU:
//   x_fp16 (2B) + x_fp32 (4B) + tmp_fp32 (4B) + dst_fp16 (2B) = 12B/elem
constexpr int64_t kSiluUbBudgetBytes = 384 * 1024;

void emitUnaryOp(Location loc, PatternRewriter &rewriter, Value srcUB,
                 Value dstUB, UnaryKind kind) {
  switch (kind) {
  case UnaryKind::RELU:
    ReluOp::create(rewriter, loc, srcUB, dstUB);
    break;
  case UnaryKind::EXP:
    ExpOp::create(rewriter, loc, srcUB, dstUB);
    break;
  case UnaryKind::RSQRT:
    RsqrtOp::create(rewriter, loc, srcUB, dstUB);
    break;
  case UnaryKind::SILU:
    llvm_unreachable("SILU must be lowered via lowerSiluDdr");
  }
}

void lowerSiluDdr(Location loc, PatternRewriter &rewriter, Value srcDDR,
                  Value dstDDR) {
  auto dstType = mlir::cast<MemRefType>(dstDDR.getType());
  const int64_t rows = dstType.getShape()[0];
  const int64_t cols = dstType.getShape()[1];
  const int64_t rowBytes = cols * 12;
  int64_t tileRows = std::max<int64_t>(1, kSiluUbBudgetBytes / rowBytes);
  tileRows = std::min(tileRows, rows);
  Type f16Ty = dstType.getElementType();
  Type f32Ty = Float32Type::get(rewriter.getContext());

  auto negOne = rewriter.getF32FloatAttr(-1.0f);
  auto posOne = rewriter.getF32FloatAttr(1.0f);

  for (int64_t r0 = 0; r0 < rows; r0 += tileRows) {
    const int64_t rCur = std::min(tileRows, rows - r0);
    auto f16TileTy = MemRefType::get({rCur, cols}, f16Ty);
    auto f32TileTy = MemRefType::get({rCur, cols}, f32Ty);

    Value x16 = memref::AllocOp::create(rewriter, loc, f16TileTy);
    Value x32 = memref::AllocOp::create(rewriter, loc, f32TileTy);
    Value tmp32 = memref::AllocOp::create(rewriter, loc, f32TileTy);
    Value y16 = memref::AllocOp::create(rewriter, loc, f16TileTy);

    Value srcTile = (r0 == 0 && rCur == rows)
                        ? srcDDR
                        : makeDdrTile(rewriter, loc, srcDDR, Value(),
                                      rewriter.getIndexAttr(r0),
                                      rewriter.getIndexAttr(0), rCur, cols);
    Value dstTile = (r0 == 0 && rCur == rows)
                        ? dstDDR
                        : makeDdrTile(rewriter, loc, dstDDR, Value(),
                                      rewriter.getIndexAttr(r0),
                                      rewriter.getIndexAttr(0), rCur, cols);

    DmaLoadOp::create(rewriter, loc, srcTile, x16);
    SyncOp::create(rewriter, loc);
    CastOp::create(rewriter, loc, x16, x32);
    SyncOp::create(rewriter, loc);
    EwiseMulOp::create(rewriter, loc, x32, Value(), tmp32, negOne);
    SyncOp::create(rewriter, loc);
    ExpOp::create(rewriter, loc, tmp32, tmp32);
    SyncOp::create(rewriter, loc);
    EwiseAddOp::create(rewriter, loc, tmp32, Value(), tmp32, posOne);
    SyncOp::create(rewriter, loc);
    EwiseDivOp::create(rewriter, loc, x32, tmp32, tmp32, FloatAttr());
    SyncOp::create(rewriter, loc);
    CastOp::create(rewriter, loc, tmp32, y16);
    SyncOp::create(rewriter, loc);
    DmaStoreOp::create(rewriter, loc, y16, dstTile);
    SyncOp::create(rewriter, loc);

    memref::DeallocOp::create(rewriter, loc, y16);
    memref::DeallocOp::create(rewriter, loc, tmp32);
    memref::DeallocOp::create(rewriter, loc, x32);
    memref::DeallocOp::create(rewriter, loc, x16);
  }
}

void lowerActDdr(Location loc, PatternRewriter &rewriter, Value srcDDR,
                 Value dstDDR, UnaryKind kind) {
  if (kind == UnaryKind::SILU) {
    lowerSiluDdr(loc, rewriter, srcDDR, dstDDR);
    return;
  }
  auto dstType = mlir::cast<MemRefType>(dstDDR.getType());
  auto tileType = MemRefType::get(dstType.getShape(), dstType.getElementType());

  Value srcUB = memref::AllocOp::create(rewriter, loc, tileType);
  Value dstUB = memref::AllocOp::create(rewriter, loc, tileType);

  DmaLoadOp::create(rewriter, loc, srcDDR, srcUB);
  SyncOp::create(rewriter, loc);
  emitUnaryOp(loc, rewriter, srcUB, dstUB, kind);
  SyncOp::create(rewriter, loc);
  DmaStoreOp::create(rewriter, loc, dstUB, dstDDR);
  SyncOp::create(rewriter, loc);

  memref::DeallocOp::create(rewriter, loc, dstUB);
  memref::DeallocOp::create(rewriter, loc, srcUB);
}

LogicalResult lowerAct(Operation *op, PatternRewriter &rewriter, Value src,
                       Value dst, UnaryKind kind) {
  Location loc = op->getLoc();
  lowerActDdr(loc, rewriter, toDDR(rewriter, loc, src),
              toDDR(rewriter, loc, dst), kind);
  rewriter.eraseOp(op);
  return success();
}

template <typename LinalgOpTy>
class NamedActLowering : public OpRewritePattern<LinalgOpTy> {
public:
  NamedActLowering(MLIRContext *context, UnaryKind kind)
      : OpRewritePattern<LinalgOpTy>(context), kind_(kind) {}

  LogicalResult matchAndRewrite(LinalgOpTy op,
                                PatternRewriter &rewriter) const override {
    auto srcType = mlir::dyn_cast<MemRefType>(op.getInputs()[0].getType());
    if (!srcType)
      return failure();
    Location loc = op.getLoc();
    if (srcType.getRank() == 3) {
      if (!srcType.hasStaticShape())
        return failure();
      Value srcDDR = toDDR(rewriter, loc, op.getInputs()[0]);
      Value dstDDR = toDDR(rewriter, loc, op.getOutputs()[0]);
      const int64_t batch = srcType.getShape()[0];
      const int64_t rows = srcType.getShape()[1];
      const int64_t cols = srcType.getShape()[2];
      for (int64_t b = 0; b < batch; ++b) {
        Value bIdx = arith::ConstantIndexOp::create(rewriter, loc, b);
        Value srcTile =
            makeDdrTile(rewriter, loc, srcDDR, bIdx, rewriter.getIndexAttr(0),
                        rewriter.getIndexAttr(0), rows, cols);
        Value dstTile =
            makeDdrTile(rewriter, loc, dstDDR, bIdx, rewriter.getIndexAttr(0),
                        rewriter.getIndexAttr(0), rows, cols);
        lowerActDdr(loc, rewriter, srcTile, dstTile, kind_);
      }
      rewriter.eraseOp(op);
      return success();
    }
    return lowerAct(op, rewriter, op.getInputs()[0], op.getOutputs()[0], kind_);
  }

private:
  UnaryKind kind_;
};

bool isNegOf(Value v, Value x) {
  if (auto neg = v.getDefiningOp<arith::NegFOp>())
    return neg.getOperand() == x;
  if (auto sub = v.getDefiningOp<arith::SubFOp>())
    return matchPattern(sub.getLhs(), m_AnyZeroFloat()) && sub.getRhs() == x;
  return false;
}

bool isSigmoidDenom(Value v, Value x) {
  auto add = v.getDefiningOp<arith::AddFOp>();
  if (!add)
    return false;
  Value expArg;
  if (matchPattern(add.getLhs(), m_OneFloat()))
    expArg = add.getRhs();
  else if (matchPattern(add.getRhs(), m_OneFloat()))
    expArg = add.getLhs();
  else
    return false;
  auto exp = expArg.getDefiningOp<math::ExpOp>();
  return exp && isNegOf(exp.getOperand(), x);
}

bool isSilu(Value root, Value x) {
  if (auto div = root.getDefiningOp<arith::DivFOp>())
    return div.getLhs() == x && isSigmoidDenom(div.getRhs(), x);
  if (auto mul = root.getDefiningOp<arith::MulFOp>()) {
    Value other;
    if (mul.getLhs() == x)
      other = mul.getRhs();
    else if (mul.getRhs() == x)
      other = mul.getLhs();
    else
      return false;
    auto div = other.getDefiningOp<arith::DivFOp>();
    return div && matchPattern(div.getLhs(), m_OneFloat()) &&
           isSigmoidDenom(div.getRhs(), x);
  }
  return false;
}

class ActLowering : public OpRewritePattern<linalg::GenericOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 1 || op.getOutputs().size() != 1)
      return failure();
    std::optional<UnaryKind> kind = matchActBody(op);
    if (!kind)
      return failure();
    return lowerAct(op, rewriter, op.getInputs()[0], op.getOutputs()[0], *kind);
  }

private:
  static std::optional<UnaryKind> matchActBody(linalg::GenericOp op) {
    Block *body = op.getBody();
    Operation *root = body->getTerminator()->getOperand(0).getDefiningOp();
    if (!root)
      return std::nullopt;
    Value input = body->getArgument(0);
    if (auto maxOp = dyn_cast<arith::MaximumFOp>(root)) {
      Value lhs = maxOp.getLhs(), rhs = maxOp.getRhs();
      if ((lhs == input && matchPattern(rhs, m_AnyZeroFloat())) ||
          (rhs == input && matchPattern(lhs, m_AnyZeroFloat())))
        return UnaryKind::RELU;
      return std::nullopt;
    }
    if (auto maxOp = dyn_cast<arith::MaxNumFOp>(root)) {
      Value lhs = maxOp.getLhs(), rhs = maxOp.getRhs();
      if ((lhs == input && matchPattern(rhs, m_AnyZeroFloat())) ||
          (rhs == input && matchPattern(lhs, m_AnyZeroFloat())))
        return UnaryKind::RELU;
      return std::nullopt;
    }
    if (isSilu(body->getTerminator()->getOperand(0), input))
      return UnaryKind::SILU;
    return std::nullopt;
  }
};

} // namespace

void populateActLowering(RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<NamedActLowering<linalg::ExpOp>>(context, UnaryKind::EXP);
  patterns.add<NamedActLowering<linalg::RsqrtOp>>(context, UnaryKind::RSQRT);
  patterns.add<ActLowering>(context);
}

} // namespace mlir::eclipse
