#include "EmitHelpers.h"

#include "eclipse/Dialect/Eclipse/EclipseOps.h"
#include "mlir/IR/Operation.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace mlir::eclipse {

namespace {

const char *engineName(EngineId eng) {
  switch (eng) {
  case EngineId::DMA:
    return "DMA";
  case EngineId::MTE:
    return "MTE";
  case EngineId::CUBE:
    return "CUBE";
  case EngineId::VEC:
    return "VEC";
  }
  return "UNKNOWN";
}

} // namespace

void emitSyncOp(Operation *op, llvm::raw_ostream &fileOS) {
  fileOS << "SYNC\n";
}

void emitEventOp(Operation *op, llvm::raw_ostream &fileOS) {
  if (auto se = mlir::dyn_cast<SetEventOp>(op)) {
    fileOS << llvm::formatv("{0,-15} engine={1} event={2:d}\n", "SET_EVENT",
                            engineName(se.getEngine()), se.getEvent());
    return;
  }
  if (auto we = mlir::dyn_cast<WaitEventOp>(op)) {
    fileOS << llvm::formatv("{0,-15} engine={1} event={2:d}\n", "WAIT_EVENT",
                            engineName(we.getEngine()), we.getEvent());
    return;
  }
  llvm_unreachable("emitEventOp: not an event op");
}

} // namespace mlir::eclipse
