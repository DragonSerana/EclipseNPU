#include "eclipse/Dialect/Eclipse/Transforms/EmitPasses.h"

#include "EmitHelpers.h"
#include "eclipse/Dialect/Eclipse/EclipseDialect.h"
#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Transforms/FoldUtils.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include <system_error>

namespace mlir::eclipse {

#define GEN_PASS_DEF_ECLIPSETOEASM
#include "EclipseEmitPasses.h.inc"

namespace {

class EclipseToEasm : public impl::EclipseToEasmBase<EclipseToEasm> {
public:
  using impl::EclipseToEasmBase<EclipseToEasm>::EclipseToEasmBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    std::error_code EC;
    llvm::raw_fd_ostream fileOS(outputFileName, EC, llvm::sys::fs::OF_None);
    if (EC) {
      module.emitError("Failed to open file ")
          << outputFileName << ". Error " << EC.message();
      signalPassFailure();
      return;
    }

    module.walk([&](scf::ForOp forOp) {
      if (failed(loopUnrollFull(forOp)))
        signalPassFailure();
    });

    mlir::OperationFolder folder(&getContext());
    module.walk([&](Operation *op) { (void)folder.tryToFold(op); });

    module->walk([&](Operation *op) {
      if (isa<DmaLoadOp, DmaStoreOp>(op))
        emitDmaOp(op, fileOS);
      else if (isa<MteLoadOp, FixpipeStoreOp>(op))
        emitMteOp(op, fileOS);
      else if (isa<SyncOp>(op))
        emitSyncOp(op, fileOS);
      else if (isa<SetEventOp, WaitEventOp>(op))
        emitEventOp(op, fileOS);
      else if (isa<MatmulOp>(op))
        emitMatmulOp(op, fileOS);
      else if (isa<EwiseAddOp, EwiseSubOp, EwiseMulOp, EwiseDivOp>(op))
        emitEwiseOp(op, fileOS);
      else if (isa<ReluOp, ExpOp, RsqrtOp, RcpOp>(op))
        emitUnaryOp(op, fileOS);
      else if (isa<CastOp>(op))
        emitCastOp(op, fileOS);
      else if (isa<ReduceOp>(op))
        emitReduceOp(op, fileOS);
    });
    fileOS << "HALT\n";
  }
};

} // namespace

} // namespace mlir::eclipse
