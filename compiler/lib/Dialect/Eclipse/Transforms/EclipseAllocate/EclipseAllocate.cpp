#include "eclipse/Dialect/Eclipse/EclipseConstants.h"
#include "eclipse/Dialect/Eclipse/EclipseDialect.h"
#include "eclipse/Dialect/Eclipse/Transforms/AllocationPasses.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "runtime/include/eclipse_isa.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdint>

namespace mlir::eclipse {

#define GEN_PASS_DEF_ECLIPSEALLOCATE
#include "EclipseAllocationPasses.h.inc"

namespace {

/// DDR 每块按 4KB 对齐前进（与 eclipse_runtime::alignUpDDR 一致）。
uint32_t ddrStepFor(MemRefType type) {
  uint64_t bytes = type.getNumElements() * type.getElementTypeBitWidth() / 8;
  return ::eclipse_runtime::alignUpDDR(bytes);
}

class EclipseAllocate : public impl::EclipseAllocateBase<EclipseAllocate> {
public:
  using impl::EclipseAllocateBase<EclipseAllocate>::EclipseAllocateBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // 激活与临时缓冲统一从 DDR_ACT_BASE 起按 4KB 对齐（模块可选 eclipse.ddr_scratch_base 指定起点）；
    // 已有显式 eclipse.ddr_addr 的参数直接保留。
    uint32_t curDdrAddr = ::eclipse_runtime::DDR_ACT_BASE;
    if (auto sb = module->getAttrOfType<IntegerAttr>("eclipse.ddr_scratch_base"))
      curDdrAddr = static_cast<uint32_t>(sb.getInt());

    OpBuilder builder_ctx(&getContext());
    module.walk([&](func::FuncOp funcOp) {
      for (uint32_t i = 0; i < funcOp.getNumArguments(); i++) {
        auto argType = funcOp.getArgumentTypes()[i];
        auto memType = mlir::dyn_cast<MemRefType>(argType);
        if (!memType)
          continue;
        if (funcOp.getArgAttr(i, "eclipse.ddr_addr"))
          continue;

        auto addrAttr = builder_ctx.getI64IntegerAttr(curDdrAddr);
        funcOp.setArgAttr(i, "eclipse.ddr_addr", addrAttr);
        curDdrAddr += ddrStepFor(memType);
      }

      if (curDdrAddr >
          ::eclipse_runtime::DDR_ADDR + ::eclipse_runtime::DDR_SIZE) {
        funcOp->emitError("DDR allocation failed: out of DDR");
        signalPassFailure();
        return;
      }
    });

    llvm::DenseMap<Value, uint32_t> goldenLayout;
    if (layout == "golden-mirror") {
      module->walk([&](MatmulOp matmulOp) {
        auto lhsAlloc = matmulOp.getLhs().getDefiningOp<memref::AllocOp>();
        auto rhsAlloc = matmulOp.getRhs().getDefiningOp<memref::AllocOp>();
        auto dstAlloc = matmulOp.getDst().getDefiningOp<memref::AllocOp>();
        if (!lhsAlloc || !rhsAlloc || !dstAlloc)
          return;
        auto dstType = mlir::cast<MemRefType>(dstAlloc.getType());
        uint64_t cSize =
            dstType.getNumElements() * dstType.getElementTypeBitWidth() / 8;
        uint32_t aAddr = ::eclipse_runtime::SRAM_ADDR;
        uint32_t bAddr = ::eclipse_runtime::SRAM_ADDR + cSize;
        uint32_t cAddr = ::eclipse_runtime::SRAM_ADDR + 2 * cSize;
        goldenLayout[lhsAlloc.getResult()] = aAddr;
        goldenLayout[rhsAlloc.getResult()] = bAddr;
        goldenLayout[dstAlloc.getResult()] = cAddr;
      });
    }

    // 按程序顺序扫 alloc/dealloc：dealloc 之后的空间可以被后面的 alloc 复用。
    // 之前是纯 bump，链式算子的中间 buffer 永远不回收，multi-head attention 直接爆 SRAM。
    struct FreeRange {
      uint32_t begin, end;
    };
    llvm::SmallVector<FreeRange, 8> freeRanges{
        {::eclipse_runtime::SRAM_ADDR,
         ::eclipse_runtime::SRAM_ADDR + ::eclipse_runtime::SRAM_SIZE}};
    auto byBegin = [](const FreeRange &a, const FreeRange &b) {
      return a.begin < b.begin;
    };

    auto takeRange = [&](uint32_t begin, uint32_t end) {
      freeRanges.erase(
          std::remove_if(freeRanges.begin(), freeRanges.end(),
                         [&](const FreeRange &r) {
                           return r.begin == begin && r.end == end;
                         }),
          freeRanges.end());
    };

    // 相邻/重叠的空闲区间合并：不合并的话，被小分配切开的碎片会让大 tile 明明够空间却放不下
    // （MLP 的 152KB tile 就撞过这个）。
    auto normalizeFree = [&]() {
      std::sort(freeRanges.begin(), freeRanges.end(), byBegin);
      llvm::SmallVector<FreeRange, 8> merged;
      for (auto &r : freeRanges) {
        if (!merged.empty() && merged.back().end >= r.begin)
          merged.back().end = std::max(merged.back().end, r.end);
        else
          merged.push_back(r);
      }
      freeRanges = merged;
    };

    auto allocRange = [&](uint32_t size, uint32_t align) -> uint32_t {
      for (auto it = freeRanges.begin(); it != freeRanges.end(); ++it) {
        uint32_t start = (it->begin + align - 1) / align * align;
        if (start + size <= it->end) {
          FreeRange r = *it;
          freeRanges.erase(it);
          if (r.begin < start)
            freeRanges.push_back({r.begin, start});
          if (start + size < r.end)
            freeRanges.push_back({start + size, r.end});
          normalizeFree();
          return start;
        }
      }
      return 0;
    };

    // dealloc 的 operand 在 RAUW 之后是 SramOp 的结果，用它反查地址/大小
    llvm::DenseMap<Value, std::pair<uint32_t, uint32_t>> sramSpans;

    // 先按程序顺序收集所有 op（后面会在遍历中 erase alloc）
    llvm::SmallVector<Operation *> ops;
    module->walk([&](Operation *op) { ops.push_back(op); });
    llvm::DenseMap<Operation *, unsigned> opIndex;
    for (unsigned i = 0; i < ops.size(); ++i)
      opIndex[ops[i]] = i;

    for (Operation *op : ops) {
      if (auto dealloc = llvm::dyn_cast<memref::DeallocOp>(op)) {
        auto it = sramSpans.find(dealloc.getMemref());
        if (it != sramSpans.end()) {
          // elide-copies 会把消费者重定向到生产者的 SRAM buffer，可能留下
          // "dealloc 之后还有 use" 的值。这种不能回收，否则被后面的 alloc 复用会踩数据。
          bool usedAfter = false;
          auto deallocIdx = opIndex.lookup(op);
          for (auto &use : dealloc.getMemref().getUses()) {
            Operation *owner = use.getOwner();
            auto it2 = opIndex.find(owner);
            if (it2 != opIndex.end() && it2->second > deallocIdx) {
              usedAfter = true;
              break;
            }
          }
          if (!usedAfter) {
            freeRanges.push_back({it->second.first,
                                  it->second.first + it->second.second});
            normalizeFree();
          }
        }
        continue;
      }
      auto alloc = llvm::dyn_cast<memref::AllocOp>(op);
      if (!alloc)
        continue;

      auto memType = mlir::cast<MemRefType>(alloc.getType());
      auto memSpace = memType.getMemorySpaceAsInt();

      bool isSRAM = true;
      if (memSpace != SRAM_MEMORY_SPACE)
        isSRAM = false;

      for (auto use : alloc->getResults().getUsers()) {
        if (auto castOp = mlir::dyn_cast<memref::MemorySpaceCastOp>(use)) {
          auto dstType = mlir::cast<MemRefType>(castOp.getType());
          if (dstType.getMemorySpaceAsInt() == DDR_MEMORY_SPACE)
            isSRAM = false;
        }
      }

      if (isSRAM) {
        auto allocNumElement = alloc.getType().getNumElements();
        auto size =
            allocNumElement * alloc.getType().getElementTypeBitWidth() / 8;

        uint64_t alignment = SRAM_ALIGNMENT;
        if (auto alignAttr = alloc.getAlignment()) {
          alignment = alignAttr.value();
        }

        uint32_t addr = 0;
        if (auto it = goldenLayout.find(alloc.getResult());
            it != goldenLayout.end()) {
          addr = it->second;
        } else {
          addr = allocRange(static_cast<uint32_t>(size),
                            static_cast<uint32_t>(alignment));
        }
        if (addr == 0) {
          alloc->emitError("SRAM allocation failed: out of SRAM");
          signalPassFailure();
          return;
        }

        OpBuilder builder(alloc);
        auto sramOp =
            SramOp::create(builder, alloc->getLoc(), alloc.getType(), addr);
        alloc.getResult().replaceAllUsesWith(sramOp.getBuffer());
        sramSpans[sramOp.getBuffer()] = {addr, static_cast<uint32_t>(size)};
        alloc.erase();
      } else {
        auto addrAttr = builder_ctx.getI64IntegerAttr(curDdrAddr);
        alloc->setAttr("eclipse.ddr_addr", addrAttr);
        curDdrAddr += ddrStepFor(memType);
      }
    }
  }
};

} // namespace

} // namespace mlir::eclipse
