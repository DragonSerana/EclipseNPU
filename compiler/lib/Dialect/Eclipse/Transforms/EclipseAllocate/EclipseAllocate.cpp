#include "eclipse/Dialect/Eclipse/EclipseConstants.h"
#include "eclipse/Dialect/Eclipse/EclipseDialect.h"
#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "eclipse/Dialect/Eclipse/Transforms/AllocationPasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "runtime/include/eclipse_isa.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>
#include <array>
#include <cstdint>

namespace mlir::eclipse {

#define GEN_PASS_DEF_ECLIPSEALLOCATE
#include "EclipseAllocationPasses.h.inc"

namespace {

uint32_t ddrStepFor(MemRefType type) {
  uint64_t bytes = type.getNumElements() * type.getElementTypeBitWidth() / 8;
  return ::eclipse_runtime::alignUpDDR(bytes);
}

uint32_t ceil16(uint32_t x) { return ((x + 15u) / 16u) * 16u; }

struct FreeRange {
  uint32_t begin;
  uint32_t end;
};

struct FreeListPool {
  llvm::SmallVector<FreeRange, 8> freeRanges;

  void init(uint32_t base, uint32_t size) {
    freeRanges.clear();
    freeRanges.push_back({base, base + size});
  }

  void normalize() {
    std::sort(freeRanges.begin(), freeRanges.end(),
              [](const FreeRange &a, const FreeRange &b) {
                return a.begin < b.begin;
              });
    llvm::SmallVector<FreeRange, 8> merged;
    for (auto &r : freeRanges) {
      if (!merged.empty() && merged.back().end >= r.begin)
        merged.back().end = std::max(merged.back().end, r.end);
      else
        merged.push_back(r);
    }
    freeRanges = merged;
  }

  uint32_t alloc(uint32_t size, uint32_t align) {
    for (auto it = freeRanges.begin(); it != freeRanges.end(); ++it) {
      uint32_t start = (it->begin + align - 1u) / align * align;
      if (start + size <= it->end) {
        FreeRange r = *it;
        freeRanges.erase(it);
        if (r.begin < start)
          freeRanges.push_back({r.begin, start});
        if (start + size < r.end)
          freeRanges.push_back({start + size, r.end});
        normalize();
        return start;
      }
    }
    return 0;
  }

  void free(uint32_t addr, uint32_t size) {
    freeRanges.push_back({addr, addr + size});
    normalize();
  }
};

int poolIndexForSpace(uint32_t space) {
  switch (space) {
  case UB_MEMORY_SPACE:
    return 0;
  case L0A_MEMORY_SPACE:
    return 1;
  case L0B_MEMORY_SPACE:
    return 2;
  case L0C_MEMORY_SPACE:
    return 3;
  default:
    return -1;
  }
}

uint64_t alignForSpace(uint32_t space) {
  switch (space) {
  case L0A_MEMORY_SPACE:
    return L0A_ALIGNMENT;
  case L0B_MEMORY_SPACE:
    return L0B_ALIGNMENT;
  case L0C_MEMORY_SPACE:
    return L0C_ALIGNMENT;
  default:
    return UB_ALIGNMENT;
  }
}

uint32_t sizeForSpace(MemRefType memType, uint32_t space) {
  uint32_t elemBytes = memType.getElementTypeBitWidth() / 8;
  if (space == L0A_MEMORY_SPACE || space == L0B_MEMORY_SPACE ||
      space == L0C_MEMORY_SPACE) {
    auto shape = memType.getShape();
    uint32_t r = ceil16(static_cast<uint32_t>(shape[0]));
    uint32_t c = ceil16(static_cast<uint32_t>(shape[1]));
    return r * c * elemBytes;
  }
  return static_cast<uint32_t>(memType.getNumElements() * elemBytes);
}

const char *spaceName(uint32_t space) {
  switch (space) {
  case UB_MEMORY_SPACE:
    return "UB";
  case L0A_MEMORY_SPACE:
    return "L0A";
  case L0B_MEMORY_SPACE:
    return "L0B";
  case L0C_MEMORY_SPACE:
    return "L0C";
  default:
    return "DDR";
  }
}

class EclipseAllocate : public impl::EclipseAllocateBase<EclipseAllocate> {
public:
  using impl::EclipseAllocateBase<EclipseAllocate>::EclipseAllocateBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    uint32_t curDdrAddr = ::eclipse_runtime::DDR_ACT_BASE;
    if (auto sb =
            module->getAttrOfType<IntegerAttr>("eclipse.ddr_scratch_base"))
      curDdrAddr = static_cast<uint32_t>(sb.getInt());

    OpBuilder builderCtx(&getContext());
    module.walk([&](func::FuncOp funcOp) {
      for (uint32_t i = 0; i < funcOp.getNumArguments(); i++) {
        auto memType = mlir::dyn_cast<MemRefType>(funcOp.getArgumentTypes()[i]);
        if (!memType)
          continue;
        if (funcOp.getArgAttr(i, "eclipse.ddr_addr"))
          continue;
        auto addrAttr = builderCtx.getI64IntegerAttr(curDdrAddr);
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

    std::array<FreeListPool, 4> pools;
    pools[0].init(::eclipse_runtime::UB_BASE, ::eclipse_runtime::UB_SIZE);
    pools[1].init(::eclipse_runtime::L0A_BASE, ::eclipse_runtime::L0A_SIZE);
    pools[2].init(::eclipse_runtime::L0B_BASE, ::eclipse_runtime::L0B_SIZE);
    pools[3].init(::eclipse_runtime::L0C_BASE, ::eclipse_runtime::L0C_SIZE);

    struct Span {
      int poolIdx;
      uint32_t addr;
      uint32_t size;
    };
    llvm::DenseMap<Value, Span> spans;

    llvm::SmallVector<Operation *> ops;
    module->walk([&](Operation *op) { ops.push_back(op); });
    llvm::DenseMap<Operation *, unsigned> opIndex;
    for (unsigned i = 0; i < ops.size(); ++i)
      opIndex[ops[i]] = i;

    for (Operation *op : ops) {
      if (auto dealloc = llvm::dyn_cast<memref::DeallocOp>(op)) {
        auto it = spans.find(dealloc.getMemref());
        if (it != spans.end()) {
          bool usedAfter = false;
          auto deallocIdx = opIndex.lookup(op);
          for (auto &use : dealloc.getMemref().getUses()) {
            auto it2 = opIndex.find(use.getOwner());
            if (it2 != opIndex.end() && it2->second > deallocIdx) {
              usedAfter = true;
              break;
            }
          }
          if (!usedAfter)
            pools[it->second.poolIdx].free(it->second.addr, it->second.size);
        }
        continue;
      }

      auto alloc = llvm::dyn_cast<memref::AllocOp>(op);
      if (!alloc)
        continue;

      auto memType = mlir::cast<MemRefType>(alloc.getType());
      uint32_t memSpace = memType.getMemorySpaceAsInt();

      bool isDdrAlloc = (memSpace == DDR_MEMORY_SPACE);
      for (auto user : alloc->getResults().getUsers()) {
        if (auto castOp = mlir::dyn_cast<memref::MemorySpaceCastOp>(user)) {
          auto dstType = mlir::cast<MemRefType>(castOp.getType());
          if (dstType.getMemorySpaceAsInt() == DDR_MEMORY_SPACE)
            isDdrAlloc = true;
        }
      }

      if (isDdrAlloc) {
        auto addrAttr = builderCtx.getI64IntegerAttr(curDdrAddr);
        alloc->setAttr("eclipse.ddr_addr", addrAttr);
        curDdrAddr += ddrStepFor(memType);
        continue;
      }

      int poolIdx = poolIndexForSpace(memSpace);
      if (poolIdx < 0) {
        alloc->emitError("unsupported memory space: ") << memSpace;
        signalPassFailure();
        return;
      }

      uint32_t size = sizeForSpace(memType, memSpace);
      uint64_t alignment = alignForSpace(memSpace);
      if (auto alignAttr = alloc.getAlignment())
        alignment = std::max(alignment, alignAttr.value());

      uint32_t addr =
          pools[poolIdx].alloc(size, static_cast<uint32_t>(alignment));
      if (addr == 0) {
        alloc->emitError(spaceName(memSpace))
            << " allocation failed: out of space (need " << size << " bytes)";
        signalPassFailure();
        return;
      }

      OpBuilder builder(alloc);
      auto bufOp =
          BufOp::create(builder, alloc->getLoc(), alloc.getType(), addr);
      alloc.getResult().replaceAllUsesWith(bufOp.getBuffer());
      spans[bufOp.getBuffer()] = {poolIdx, addr, size};
      alloc.erase();
    }
  }
};

} // namespace

} // namespace mlir::eclipse
