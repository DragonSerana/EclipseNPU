#include "eclipse/Dialect/Eclipse/EclipseDialect.h"
#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "eclipse/Dialect/Eclipse/EclipseOps.h.inc"
#include "eclipse/Dialect/Eclipse/Transforms/ElideCopiesPasses.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::eclipse {

#define GEN_PASS_DEF_ECLIPSEELIDECOPIES
#include "EclipseElideCopiesPasses.h.inc"

namespace {
struct Match {
  DmaStoreOp storeOp;
  DmaLoadOp loadOp;
};

Value getCastSource(Value v) {
  while (auto *defOp = v.getDefiningOp()) {
    if (auto castOp = dyn_cast<memref::MemorySpaceCastOp>(defOp))
      v = castOp.getSource();
    else
      break;
  }
  return v;
}

bool viewOnlyFeedsStore(Operation *viewOp, DmaStoreOp storeOp) {
  for (auto &vUse : viewOp->getResult(0).getUses()) {
    Operation *v = vUse.getOwner();
    if (v == storeOp.getOperation())
      continue;
    if (isa<memref::MemorySpaceCastOp, memref::SubViewOp>(v))
      continue;
    return false;
  }
  return true;
}

bool rootIsDead(DmaStoreOp storeOp) {
  auto base = getCastSource(storeOp.getDst());

  for (auto const &user : base.getUsers()) {
    // 获取storeOp的存放DDR的value，找到他的使用者，必须是subview/castop
    if (mlir::isa<memref::SubViewOp, memref::MemorySpaceCastOp>(user)) {
      // 递归判断这个 value只能被store消费，穿透subview/castop搜索
      if (!viewOnlyFeedsStore(user, storeOp))
        return false;
    } else {
      return false;
    }
  }
  return true;
}

class EclipseElideCopies
    : public impl::EclipseElideCopiesBase<EclipseElideCopies> {
public:
  using impl::EclipseElideCopiesBase<
      EclipseElideCopies>::EclipseElideCopiesBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    llvm::SmallVector<Match, 4> matchList;
    DenseMap<Value, DmaStoreOp> lastStore;

    module->walk([&](Operation *op) {
      if (auto storeOp = dyn_cast<DmaStoreOp>(op)) {
        Value storeKey = getCastSource(storeOp.getDst());
        lastStore[storeKey] = storeOp;
      } else if (auto loadOp = dyn_cast<DmaLoadOp>(op)) {
        Value loadKey = getCastSource(loadOp.getSrc());
        auto it = lastStore.find(loadKey);
        if (it == lastStore.end())
          return;

        auto storeOp = it->second;
        if (storeOp->getBlock() != loadOp->getBlock())
          return;

        matchList.push_back({storeOp, loadOp});
      }
    });

    for (auto &m : matchList) {
      // 消费方为 load 建的 SRAM tile 在 elide 后没用了；它自己的 dealloc 也要一起删，
      // 否则 replaceAllUsesWith 会把 dealloc 改指向生产者的 buffer（同一块被 dealloc 两次）。
      SmallVector<memref::DeallocOp, 2> deadDeallocs;
      for (OpOperand &use : m.loadOp.getDst().getUses())
        if (auto d = dyn_cast<memref::DeallocOp>(use.getOwner()))
          deadDeallocs.push_back(d);
      for (auto d : deadDeallocs)
        d->erase();
      m.loadOp.getDst().replaceAllUsesWith(m.storeOp.getSrc());
      m.loadOp.erase();
    }

    DenseSet<DmaStoreOp> done;
    for (auto &m : matchList) {
      if (!done.insert(m.storeOp).second)
        continue;

      if (rootIsDead(m.storeOp))
        m.storeOp.erase();
    }

    // elide 把消费者用的 load 换成生产者的 SRAM buffer，于是这些 buffer 的 dealloc
    // 落在了最后一次使用之前。把 dealloc 挪到最后一次使用（所在的最外层 op）之后：
    // 否则分配器只能保守地不回收，一堆"死不掉"的大 tile 会把 SRAM 吃光。
    SmallVector<memref::DeallocOp, 16> deallocs;
    module->walk([&](memref::DeallocOp d) { deallocs.push_back(d); });
    for (memref::DeallocOp dealloc : deallocs) {
      Block *block = dealloc->getBlock();
      if (!block)
        continue;
      Value v = dealloc.getMemref();
      llvm::SmallPtrSet<Operation *, 8> topUsers;
      for (OpOperand &use : v.getUses()) {
        Operation *owner = use.getOwner();
        if (owner == dealloc)
          continue;
        Operation *top = owner;
        while (top && top->getBlock() != block)
          top = top->getParentOp();
        if (top && top->getBlock() == block)
          topUsers.insert(top);
      }
      Operation *lastOp = nullptr;
      bool seenDealloc = false;
      bool needMove = false;
      for (Operation &op : *block) {
        if (&op == dealloc)
          seenDealloc = true;
        if (topUsers.contains(&op)) {
          lastOp = &op;
          if (seenDealloc)
            needMove = true;
        }
      }
      if (needMove && lastOp && lastOp != dealloc)
        dealloc->moveAfter(lastOp);
    }
  }
};

} // namespace

} // namespace mlir::eclipse
