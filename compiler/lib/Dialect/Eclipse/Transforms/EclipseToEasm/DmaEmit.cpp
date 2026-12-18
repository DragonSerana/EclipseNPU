#include "EmitHelpers.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "runtime/include/eclipse_isa.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>

using namespace mlir;

namespace mlir::eclipse {

namespace {

/// 取 DMA 源/目的在 DDR 里的物理地址：既可能是函数实参（带 eclipse.ddr_addr
/// 属性），也可能是带该属性的 alloc。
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

/// 一条 DMA 涉及的 DDR 视图：根基址 + 线性元素偏移 + 2D tile 几何。
/// 支持任意嵌套的 cast / memory_space_cast / subview 链（rank-reduced subview、memref 形态的
/// kernel、写进 KV cache 切片都靠它）。静态 stride 优先用类型里的；动态 stride（bufferize 出来的
/// 函数实参）按 packed 行主序兜底。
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

/// 类型里带的全是静态 stride 时返回 true（identity / 静态 strided 都算）。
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

/// 动态 stride 的退化路径：按 packed 行主序推（老行为）。
void packedStridesOf(MemRefType type, SmallVectorImpl<int64_t> &strides) {
  strides.clear();
  for (size_t i = 0; i < type.getRank(); ++i)
    strides.push_back(packedStride(type.getShape(), i));
}

DdrView resolveDdrView(Value view) {
  DdrView info;

  // 从外层往里剥，收集 subview（外层在前）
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
  Value root = cur;
  uint32_t base = ddrBaseAddr(root);
  if (base == 0)
    return info;
  auto rootType = mlir::dyn_cast<MemRefType>(root.getType());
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
  // 从最内层（贴近 root 的）往最外层叠
  for (auto it = subs.rbegin(); it != subs.rend(); ++it) {
    auto sub = *it;
    auto offsets = sub.getMixedOffsets();
    auto sizes = sub.getMixedSizes();
    if (offsets.size() != curStrides.size())
      return info;
    int64_t off = 0;
    for (size_t i = 0; i < offsets.size(); ++i)
      off += getV(offsets[i]) * curStrides[i];
    linear += off;

    auto resType = mlir::cast<MemRefType>(sub.getType());
    SmallVector<int64_t, 8> newStrides;
    if (!hasStaticStrides(resType, newStrides)) {
      // 动态 stride（bufferize 出来的实参）：按 source strides × subview 步长推，
      // rank-reduced 的丢掉被降的 unit 维
      SmallVector<int64_t, 8> subStrides;
      for (auto &f : sub.getMixedStrides())
        subStrides.push_back(getV(f));
      llvm::SmallBitVector dropped = sub.getDroppedDims();
      for (size_t i = 0; i < curStrides.size(); ++i) {
        if (i < dropped.size() && dropped.test(i))
          continue;
        newStrides.push_back(curStrides[i] * subStrides[i]);
      }
      if (newStrides.size() != static_cast<size_t>(resType.getRank())) {
        // 兜底：按结果类型 packed 推（不应该走到，走到也至少是行主序）
        packedStridesOf(resType, newStrides);
      }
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

uint32_t emitDmaLoadOp(DmaLoadOp dmaloadOp, llvm::raw_ostream &fileOS,
                       uint32_t descAddr) {
  uint32_t sram = dmaloadOp.getDst().getDefiningOp<SramOp>().getAddr();

  DdrView view = resolveDdrView(dmaloadOp.getSrc());
  if (!view.ok)
    return descAddr;

  uint32_t addr = view.base + static_cast<uint32_t>(view.linearElem) * view.elemBytes;
  uint32_t srcStride = view.rowStrideElems * view.elemBytes;
  uint32_t dstStride = view.cols * view.elemBytes;
  // ISA 的 cols/stride 以 2 字节为单位（i32 数组按 cols=2*count 表达）
  uint32_t colsUnit = view.cols * view.elemBytes / eclipse_runtime::DTYPE_SIZE;

  fileOS << llvm::formatv("{0,-15} desc={1:x} sram={2:x} ddr={3:x} "
                          "rows={4:d} cols={5:d} srcStride={6:d} "
                          "dstStride={7:d}\n",
                          "DMA_LOAD", descAddr, sram, addr, view.rows, colsUnit,
                          srcStride, dstStride);

  return descAddr + DESC_LEN;
}

uint32_t emitDmaStoreOp(DmaStoreOp dmastoreOp, llvm::raw_ostream &fileOS,
                        uint32_t descAddr) {
  uint32_t sram = dmastoreOp.getSrc().getDefiningOp<SramOp>().getAddr();

  DdrView view = resolveDdrView(dmastoreOp.getDst());
  if (!view.ok)
    return descAddr;

  uint32_t addr = view.base + static_cast<uint32_t>(view.linearElem) * view.elemBytes;
  uint32_t colsUnit = view.cols * view.elemBytes / eclipse_runtime::DTYPE_SIZE;
  uint32_t srcStride = view.cols * view.elemBytes;
  uint32_t dstStride = view.rowStrideElems * view.elemBytes;

  fileOS << llvm::formatv(
      "{0,-15} desc={1:x} sram={2:x} ddr={3:x} rows={4:d} cols={5:d} "
      "srcStride={6:d} dstStride={7:d}\n",
      "DMA_STORE", descAddr, sram, addr, view.rows, colsUnit, srcStride,
      dstStride);

  return descAddr + DESC_LEN;
}

} // namespace

uint32_t emitDmaOp(Operation *op, llvm::raw_ostream &fileOS,
                   uint32_t descAddr) {
  if (auto dmaloadOp = mlir::dyn_cast<DmaLoadOp>(op))
    return emitDmaLoadOp(dmaloadOp, fileOS, descAddr);
  if (auto dmastoreOp = mlir::dyn_cast<DmaStoreOp>(op))
    return emitDmaStoreOp(dmastoreOp, fileOS, descAddr);
  llvm_unreachable("emitDmaOp: not a DMA op");
}

} // namespace mlir::eclipse
