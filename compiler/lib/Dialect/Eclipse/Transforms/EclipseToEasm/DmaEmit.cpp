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
/// 支持 2D 基址（原来的情形）和 3D 基址 + rank-reduced subview（batch 的情形）。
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

DdrView resolveDdrView(Value view) {
  DdrView info;
  while (auto castOp = view.getDefiningOp<memref::CastOp>())
    view = castOp.getSource();

  memref::SubViewOp sub;
  if (auto s = view.getDefiningOp<memref::SubViewOp>()) {
    sub = s;
    view = s.getSource();
  }
  while (auto castOp = view.getDefiningOp<memref::CastOp>())
    view = castOp.getSource();

  auto castOp = view.getDefiningOp<memref::MemorySpaceCastOp>();
  if (!castOp)
    return info;
  Value root = castOp.getSource();
  auto rootType = mlir::cast<MemRefType>(root.getType());
  if (!rootType.hasStaticShape())
    return info;
  auto shape = rootType.getShape();
  if (shape.size() < 2)
    return info;

  auto getV = [](OpFoldResult f) -> int64_t {
    if (auto v = getConstantIntValue(f))
      return *v;
    return mlir::cast<arith::ConstantIndexOp>(
               mlir::cast<Value>(f).getDefiningOp())
        .value();
  };

  const size_t last = shape.size() - 1;
  info.base = ddrBaseAddr(root);
  info.elemBytes = rootType.getElementTypeBitWidth() / 8;
  info.rowStrideElems = static_cast<uint32_t>(packedStride(shape, last - 1));

  if (sub) {
    auto offsets = sub.getMixedOffsets();
    auto sizes = sub.getMixedSizes();
    if (offsets.size() != shape.size() || sizes.size() != shape.size())
      return info;
    uint64_t lin = 0;
    for (size_t i = 0; i < shape.size(); ++i)
      lin += static_cast<uint64_t>(getV(offsets[i])) * packedStride(shape, i);
    info.linearElem = lin;
    info.rows = static_cast<uint32_t>(getV(sizes[last - 1]));
    info.cols = static_cast<uint32_t>(getV(sizes[last]));
  } else {
    info.rows = static_cast<uint32_t>(shape[last - 1]);
    info.cols = static_cast<uint32_t>(shape[last]);
  }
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
