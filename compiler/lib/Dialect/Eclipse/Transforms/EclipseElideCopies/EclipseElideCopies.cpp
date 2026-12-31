#include "eclipse/Dialect/Eclipse/EclipseDialect.h"
#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "eclipse/Dialect/Eclipse/EclipseOps.h.inc"
#include "eclipse/Dialect/Eclipse/Transforms/ElideCopiesPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>

namespace mlir::eclipse {

#define GEN_PASS_DEF_ECLIPSEELIDECOPIES
#include "EclipseElideCopiesPasses.h.inc"

namespace {
struct Match {
  DmaStoreOp storeOp;
  DmaLoadOp loadOp;
};

struct MemKey {
  Value root;
  bool isWholeRoot = false;
  bool valid = false;
  SmallVector<int64_t, 4> offsets;
  SmallVector<int64_t, 4> sizes;
  SmallVector<int64_t, 4> strides;

  bool exactEquals(const MemKey &o) const {
    if (!valid || !o.valid || root != o.root)
      return false;
    if (isWholeRoot && o.isWholeRoot)
      return true;
    if (isWholeRoot != o.isWholeRoot)
      return false;
    return offsets == o.offsets && sizes == o.sizes && strides == o.strides;
  }

  /// 保守判断两个访问区间是否可能重叠；不确定时返回 true。
  bool mayOverlap(const MemKey &o) const {
    if (root != o.root)
      return false;
    if (!valid || !o.valid || isWholeRoot || o.isWholeRoot)
      return true;
    if (offsets.size() != o.offsets.size() ||
        strides.size() != o.strides.size())
      return true;
    for (size_t i = 0; i < offsets.size(); ++i) {
      if (strides[i] != 1 || o.strides[i] != 1)
        return true;
      int64_t a0 = offsets[i], a1 = offsets[i] + sizes[i];
      int64_t b0 = o.offsets[i], b1 = o.offsets[i] + o.sizes[i];
      if (a1 <= b0 || b1 <= a0)
        return false;
    }
    return true;
  }
};

std::optional<int64_t> constIndexVal(OpFoldResult ofr) {
  if (auto v = getConstantIntValue(ofr))
    return *v;
  if (auto val = llvm::dyn_cast<Value>(ofr)) {
    if (auto cst = val.getDefiningOp<arith::ConstantIndexOp>())
      return cst.value();
  }
  return std::nullopt;
}

Value stripCasts(Value v) {
  while (auto *defOp = v.getDefiningOp()) {
    if (auto castOp = dyn_cast<memref::MemorySpaceCastOp>(defOp))
      v = castOp.getSource();
    else if (auto castOp = dyn_cast<memref::CastOp>(defOp))
      v = castOp.getSource();
    else
      break;
  }
  return v;
}

MemKey makeMemKey(Value v) {
  MemKey key;
  v = stripCasts(v);
  if (auto sub = v.getDefiningOp<memref::SubViewOp>()) {
    Value base = stripCasts(sub.getSource());
    // 只处理一层静态 subview，嵌套 subview 保守标为 invalid
    if (base.getDefiningOp<memref::SubViewOp>()) {
      key.root =
          stripCasts(base.getDefiningOp<memref::SubViewOp>().getSource());
      while (auto outer = key.root.getDefiningOp<memref::SubViewOp>())
        key.root = stripCasts(outer.getSource());
      key.valid = false;
      return key;
    }
    key.root = base;
    for (auto ofr : sub.getMixedOffsets()) {
      auto c = constIndexVal(ofr);
      if (!c)
        return key;
      key.offsets.push_back(*c);
    }
    for (auto ofr : sub.getMixedSizes()) {
      auto c = constIndexVal(ofr);
      if (!c)
        return key;
      key.sizes.push_back(*c);
    }
    for (auto ofr : sub.getMixedStrides()) {
      auto c = constIndexVal(ofr);
      if (!c)
        return key;
      key.strides.push_back(*c);
    }
    key.valid = true;
    return key;
  }
  key.root = v;
  key.isWholeRoot = true;
  key.valid = true;
  return key;
}

bool storeIsDead(DmaStoreOp storeOp, ArrayRef<DmaLoadOp> remainingLoads) {
  MemKey sKey = makeMemKey(storeOp.getDst());
  if (!sKey.root || llvm::isa<BlockArgument>(sKey.root))
    return false;
  for (DmaLoadOp loadOp : remainingLoads) {
    MemKey lKey = makeMemKey(loadOp.getSrc());
    if (sKey.mayOverlap(lKey))
      return false;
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
    llvm::SmallVector<Match, 16> matchList;
    DenseMap<Value, SmallVector<std::pair<MemKey, DmaStoreOp>, 8>> lastStores;

    module->walk([&](Operation *op) {
      if (auto storeOp = dyn_cast<DmaStoreOp>(op)) {
        MemKey sKey = makeMemKey(storeOp.getDst());
        auto &entries = lastStores[sKey.root];
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [&](const auto &e) {
                                       return sKey.mayOverlap(e.first);
                                     }),
                      entries.end());
        if (sKey.valid)
          entries.push_back({sKey, storeOp});
      } else if (auto loadOp = dyn_cast<DmaLoadOp>(op)) {
        MemKey lKey = makeMemKey(loadOp.getSrc());
        if (!lKey.valid)
          return;
        auto it = lastStores.find(lKey.root);
        if (it == lastStores.end())
          return;
        for (const auto &entry : it->second) {
          if (entry.first.exactEquals(lKey) &&
              entry.second->getBlock() == loadOp->getBlock()) {
            matchList.push_back({entry.second, loadOp});
            break;
          }
        }
      }
    });

    for (auto &m : matchList) {
      // 消费方为 load 建的 SRAM tile 在 elide 后没用了；它自己的 dealloc
      // 也要一起删， 否则 replaceAllUsesWith 会把 dealloc 改指向生产者的
      // buffer（同一块被 dealloc 两次）。
      SmallVector<memref::DeallocOp, 2> deadDeallocs;
      for (OpOperand &use : m.loadOp.getDst().getUses())
        if (auto d = dyn_cast<memref::DeallocOp>(use.getOwner()))
          deadDeallocs.push_back(d);
      for (auto d : deadDeallocs)
        d->erase();
      m.loadOp.getDst().replaceAllUsesWith(m.storeOp.getSrc());
      m.loadOp.erase();
    }

    SmallVector<DmaLoadOp, 32> remainingLoads;
    module->walk([&](DmaLoadOp loadOp) { remainingLoads.push_back(loadOp); });

    DenseSet<DmaStoreOp> done;
    for (auto &m : matchList) {
      if (!done.insert(m.storeOp).second)
        continue;
      if (storeIsDead(m.storeOp, remainingLoads))
        m.storeOp.erase();
    }

    // elide 把消费者用的 load 换成生产者的 SRAM buffer，于是这些 buffer 的
    // dealloc 落在了最后一次使用之前。把 dealloc 挪到最后一次使用（所在的最外层
    // op）之后： 否则分配器只能保守地不回收，一堆"死不掉"的大 tile 会把 SRAM
    // 吃光。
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
