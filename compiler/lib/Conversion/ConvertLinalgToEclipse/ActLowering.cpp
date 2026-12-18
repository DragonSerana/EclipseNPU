#include "LinalgToEclipseCommon.h"
#include "LinalgToEclipsePatterns.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include <optional>

using namespace mlir;

namespace mlir::eclipse {

namespace {

/// 2D 的 ACT 本体：srcDDR/dstDDR 已经是 DDR 视图。
void lowerActDdr(Location loc, PatternRewriter &rewriter, Value srcDDR,
                 Value dstDDR, ActKind kind) {
  auto dstType = mlir::cast<MemRefType>(dstDDR.getType());
  auto tileType = MemRefType::get(dstType.getShape(), dstType.getElementType());

  Value srcSram = memref::AllocOp::create(rewriter, loc, tileType);
  Value dstSram = memref::AllocOp::create(rewriter, loc, tileType);

  DmaLoadOp::create(rewriter, loc, srcDDR, srcSram);
  SyncOp::create(rewriter, loc);

  auto kindAttr = ActKindAttr::get(rewriter.getContext(), kind);
  ActOp::create(rewriter, loc, srcSram, dstSram, kindAttr);

  SyncOp::create(rewriter, loc);
  DmaStoreOp::create(rewriter, loc, dstSram, dstDDR);
  SyncOp::create(rewriter, loc);

  memref::DeallocOp::create(rewriter, loc, dstSram);
  memref::DeallocOp::create(rewriter, loc, srcSram);
}

/// 把 src/dst 的 DDR 视图各搬一块进 SRAM，跑一条带 kind 的 ACT，再搬回。
LogicalResult lowerAct(Operation *op, PatternRewriter &rewriter, Value src,
                       Value dst, ActKind kind) {
  Location loc = op->getLoc();
  lowerActDdr(loc, rewriter, toDDR(rewriter, loc, src),
              toDDR(rewriter, loc, dst), kind);
  rewriter.eraseOp(op);
  return success();
}

/// 具名一元 op（linalg.exp / linalg.rsqrt）→ eclipse.act{kind}。
template <typename LinalgOpTy>
class NamedActLowering : public OpRewritePattern<LinalgOpTy> {
public:
  NamedActLowering(MLIRContext *context, ActKind kind)
      : OpRewritePattern<LinalgOpTy>(context), kind_(kind) {}

  LogicalResult matchAndRewrite(LinalgOpTy op,
                                PatternRewriter &rewriter) const override {
    auto srcType = mlir::dyn_cast<MemRefType>(op.getInputs()[0].getType());
    if (!srcType)
      return failure();
    Location loc = op.getLoc();

    // 3D：逐 batch 发一条 ACT（[B,M,N] → 每 batch 一个 [M,N] tile）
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
        Value srcTile = makeDdrTile(rewriter, loc, srcDDR, bIdx,
                                    rewriter.getIndexAttr(0),
                                    rewriter.getIndexAttr(0), rows, cols);
        Value dstTile = makeDdrTile(rewriter, loc, dstDDR, bIdx,
                                    rewriter.getIndexAttr(0),
                                    rewriter.getIndexAttr(0), rows, cols);
        lowerActDdr(loc, rewriter, srcTile, dstTile, kind_);
      }
      rewriter.eraseOp(op);
      return success();
    }

    return lowerAct(op, rewriter, op.getInputs()[0], op.getOutputs()[0], kind_);
  }

private:
  ActKind kind_;
};

/// silu 的两种等价写法（SwiGLU 的 CFN 拆出来就是这个）：
///   x / (1 + exp(-x))
///   x * (1 / (1 + exp(-x)))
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

    std::optional<ActKind> kind = matchActBody(op);
    if (!kind)
      return failure();

    return lowerAct(op, rewriter, op.getInputs()[0], op.getOutputs()[0], *kind);
  }

private:
  /// 目前只认 `max(x, 0)`（relu）。maximumf 和 maxnumf 都接，因为 canonicalize
  /// 或前端可能给出任一个。
  static std::optional<ActKind> matchActBody(linalg::GenericOp op) {
    Block *body = op.getBody();
    Operation *root = body->getTerminator()->getOperand(0).getDefiningOp();
    if (!root)
      return std::nullopt;

    Value input = body->getArgument(0);

    if (auto maxOp = dyn_cast<arith::MaximumFOp>(root)) {
      Value lhs = maxOp.getLhs(), rhs = maxOp.getRhs();
      if ((lhs == input && matchPattern(rhs, m_AnyZeroFloat())) ||
          (rhs == input && matchPattern(lhs, m_AnyZeroFloat())))
        return ActKind::RELU;
      return std::nullopt;
    }
    if (auto maxOp = dyn_cast<arith::MaxNumFOp>(root)) {
      Value lhs = maxOp.getLhs(), rhs = maxOp.getRhs();
      if ((lhs == input && matchPattern(rhs, m_AnyZeroFloat())) ||
          (rhs == input && matchPattern(lhs, m_AnyZeroFloat())))
        return ActKind::RELU;
      return std::nullopt;
    }

    if (isSilu(body->getTerminator()->getOperand(0), input))
      return ActKind::SILU;
    return std::nullopt;
  }
};

} // namespace

void populateActLowering(RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<NamedActLowering<linalg::ExpOp>>(context, ActKind::EXP);
  patterns.add<NamedActLowering<linalg::RsqrtOp>>(context, ActKind::RSQRT);
  patterns.add<ActLowering>(context);
}

} // namespace mlir::eclipse
