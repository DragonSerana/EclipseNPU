#include "EmitHelpers.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>

using namespace mlir;

namespace mlir::eclipse {

namespace {

uint32_t ddrBaseAddr(Value base) {
  if (auto blockArg = mlir::dyn_cast<BlockArgument>(base)) {
    auto funcOp =
        mlir::dyn_cast<func::FuncOp>(blockArg.getOwner()->getParentOp());
    auto addrAttr =
        funcOp.getArgAttr(blockArg.getArgNumber(), "eclipse.ddr_addr");
    return static_cast<uint32_t>(mlir::cast<IntegerAttr>(addrAttr).getInt());
  }
  if (auto allocOp = base.getDefiningOp<memref::AllocOp>()) {
    auto addrAttr = allocOp->getAttrOfType<IntegerAttr>("eclipse.ddr_addr");
    return static_cast<uint32_t>(addrAttr.getValue().getZExtValue());
  }
  return 0;
}

struct DdrView {
  bool ok = false;
  uint32_t base = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint64_t linearElem = 0;
  uint32_t rowStrideElems = 0;
  uint32_t elemBytes = 2;
};

int64_t packedStride(ArrayRef<int64_t> shape, int64_t dim) {
  int64_t s = 1;
  for (size_t i = dim + 1; i < shape.size(); ++i)
    s *= shape[i];
  return s;
}

bool hasStaticStrides(MemRefType type, SmallVectorImpl<int64_t> &strides) {
  if (!type.hasStaticShape())
    return false;
  int64_t offset = 0;
  SmallVector<int64_t, 8> st;
  if (failed(type.getStridesAndOffset(st, offset)))
    return false;
  for (int64_t v : st)
    if (ShapedType::isDynamic(v))
      return false;
  strides.assign(st.begin(), st.end());
  return true;
}

void packedStridesOf(MemRefType type, SmallVectorImpl<int64_t> &strides) {
  strides.clear();
  for (size_t i = 0; i < type.getRank(); ++i)
    strides.push_back(packedStride(type.getShape(), i));
}

DdrView resolveDdrView(Value view) {
  DdrView info;
  SmallVector<memref::SubViewOp, 4> subs;
  Value cur = view;
  while (true) {
    if (auto castOp = cur.getDefiningOp<memref::CastOp>()) {
      cur = castOp.getSource();
      continue;
    }
    if (auto castOp = cur.getDefiningOp<memref::MemorySpaceCastOp>()) {
      cur = castOp.getSource();
      continue;
    }
    if (auto sub = cur.getDefiningOp<memref::SubViewOp>()) {
      subs.push_back(sub);
      cur = sub.getSource();
      continue;
    }
    break;
  }
  uint32_t base = ddrBaseAddr(cur);
  if (base == 0)
    return info;
  auto rootType = mlir::dyn_cast<MemRefType>(cur.getType());
  if (!rootType || rootType.getRank() < 2)
    return info;
  SmallVector<int64_t, 8> curStrides;
  if (!hasStaticStrides(rootType, curStrides))
    packedStridesOf(rootType, curStrides);

  auto getV = [](OpFoldResult f) -> int64_t {
    if (auto v = getConstantIntValue(f))
      return *v;
    return mlir::cast<arith::ConstantIndexOp>(
               mlir::cast<Value>(f).getDefiningOp())
        .value();
  };

  int64_t linear = 0;
  for (auto it = subs.rbegin(); it != subs.rend(); ++it) {
    auto sub = *it;
    auto offsets = sub.getMixedOffsets();
    if (offsets.size() != curStrides.size())
      return info;
    int64_t off = 0;
    for (size_t i = 0; i < offsets.size(); ++i)
      off += getV(offsets[i]) * curStrides[i];
    linear += off;

    auto resType = mlir::cast<MemRefType>(sub.getType());
    SmallVector<int64_t, 8> newStrides;
    if (!hasStaticStrides(resType, newStrides)) {
      SmallVector<int64_t, 8> subStrides;
      for (auto &f : sub.getMixedStrides())
        subStrides.push_back(getV(f));
      llvm::SmallBitVector dropped = sub.getDroppedDims();
      for (size_t i = 0; i < curStrides.size(); ++i) {
        if (i < dropped.size() && dropped.test(i))
          continue;
        newStrides.push_back(curStrides[i] * subStrides[i]);
      }
      if (newStrides.size() != static_cast<size_t>(resType.getRank()))
        packedStridesOf(resType, newStrides);
    }
    curStrides = newStrides;
  }

  auto viewType = mlir::dyn_cast<MemRefType>(view.getType());
  if (!viewType || viewType.getRank() < 2)
    return info;
  auto shape = viewType.getShape();
  info.base = base;
  info.elemBytes = rootType.getElementTypeBitWidth() / 8;
  info.linearElem = static_cast<uint64_t>(linear);
  info.rows = static_cast<uint32_t>(shape[shape.size() - 2]);
  info.cols = static_cast<uint32_t>(shape[shape.size() - 1]);
  info.rowStrideElems =
      static_cast<uint32_t>(curStrides[curStrides.size() - 2]);
  info.ok = true;
  return info;
}

const char *dtypeSuffix(Type elemType) {
  return elemType.isF32() ? " dtype=fp32" : "";
}

} // namespace

void emitDmaOp(Operation *op, llvm::raw_ostream &fileOS) {
  if (auto loadOp = mlir::dyn_cast<DmaLoadOp>(op)) {
    uint32_t local = loadOp.getDst().getDefiningOp<BufOp>().getAddr();
    DdrView view = resolveDdrView(loadOp.getSrc());
    if (!view.ok)
      return;
    uint32_t addr =
        view.base + static_cast<uint32_t>(view.linearElem) * view.elemBytes;
    uint32_t rowBytes = view.cols * view.elemBytes;
    uint32_t srcStride = view.rowStrideElems * view.elemBytes;
    uint32_t dstStride = rowBytes;
    auto elemTy =
        mlir::cast<MemRefType>(loadOp.getDst().getType()).getElementType();
    fileOS << llvm::formatv(
        "{0,-15} local={1:x} ddr={2:x} rows={3:d} rowBytes={4:d} "
        "srcStride={5:d} dstStride={6:d}{7}\n",
        "DMA_LOAD", local, addr, view.rows, rowBytes, srcStride, dstStride,
        dtypeSuffix(elemTy));
    return;
  }
  if (auto storeOp = mlir::dyn_cast<DmaStoreOp>(op)) {
    uint32_t local = storeOp.getSrc().getDefiningOp<BufOp>().getAddr();
    DdrView view = resolveDdrView(storeOp.getDst());
    if (!view.ok)
      return;
    uint32_t addr =
        view.base + static_cast<uint32_t>(view.linearElem) * view.elemBytes;
    uint32_t rowBytes = view.cols * view.elemBytes;
    uint32_t srcStride = rowBytes;
    uint32_t dstStride = view.rowStrideElems * view.elemBytes;
    auto elemTy =
        mlir::cast<MemRefType>(storeOp.getSrc().getType()).getElementType();
    fileOS << llvm::formatv(
        "{0,-15} local={1:x} ddr={2:x} rows={3:d} rowBytes={4:d} "
        "srcStride={5:d} dstStride={6:d}{7}\n",
        "DMA_STORE", local, addr, view.rows, rowBytes, srcStride, dstStride,
        dtypeSuffix(elemTy));
    return;
  }
  llvm_unreachable("emitDmaOp: not a DMA op");
}

void emitMteOp(Operation *op, llvm::raw_ostream &fileOS) {
  if (auto mte = mlir::dyn_cast<MteLoadOp>(op)) {
    uint32_t dst = mte.getDst().getDefiningOp<BufOp>().getAddr();
    uint32_t src = mte.getSrc().getDefiningOp<BufOp>().getAddr();
    auto srcShape = mlir::cast<MemRefType>(mte.getSrc().getType()).getShape();
    uint32_t rows = static_cast<uint32_t>(srcShape[0]);
    uint32_t cols = static_cast<uint32_t>(srcShape[1]);
    uint32_t srcStride = cols * 2u;
    fileOS << llvm::formatv("{0,-15} dst={1:x} src={2:x} rows={3:d} cols={4:d} "
                            "srcStride={5:d}{6}\n",
                            "MTE_LOAD", dst, src, rows, cols, srcStride,
                            mte.getTranspose() ? " trans=1" : "");
    return;
  }
  if (auto fp = mlir::dyn_cast<FixpipeStoreOp>(op)) {
    uint32_t dst = fp.getDst().getDefiningOp<BufOp>().getAddr();
    uint32_t src = fp.getSrc().getDefiningOp<BufOp>().getAddr();
    auto dstTy = mlir::cast<MemRefType>(fp.getDst().getType());
    uint32_t rows = static_cast<uint32_t>(dstTy.getShape()[0]);
    uint32_t cols = static_cast<uint32_t>(dstTy.getShape()[1]);
    bool dstFp32 = dstTy.getElementType().isF32();
    uint32_t dstStride = cols * (dstFp32 ? 4u : 2u);
    fileOS << llvm::formatv(
        "{0,-15} dst={1:x} src={2:x} rows={3:d} cols={4:d} dstStride={5:d} "
        "dstDtype={6}",
        "FIXPIPE_STORE", dst, src, rows, cols, dstStride,
        dstFp32 ? "fp32" : "fp16");
    if (Value bias = fp.getBias()) {
      uint32_t biasAddr = bias.getDefiningOp<BufOp>().getAddr();
      bool bFp32 =
          mlir::cast<MemRefType>(bias.getType()).getElementType().isF32();
      fileOS << llvm::formatv(" bias={0:x} biasDtype={1}", biasAddr,
                              bFp32 ? "fp32" : "fp16");
    }
    if (fp.getRelu())
      fileOS << " relu=1";
    fileOS << "\n";
    return;
  }
  llvm_unreachable("emitMteOp: not an MTE/Fixpipe op");
}

} // namespace mlir::eclipse
