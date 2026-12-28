#ifndef ECLIPSE_TRANSFORMS_ECLIPSETOEASM_EMITHELPERS_H
#define ECLIPSE_TRANSFORMS_ECLIPSETOEASM_EMITHELPERS_H

#include "llvm/Support/raw_ostream.h"

namespace mlir {
class Operation;

namespace eclipse {

void emitDmaOp(Operation *op, llvm::raw_ostream &fileOS);
void emitMteOp(Operation *op, llvm::raw_ostream &fileOS);
void emitSyncOp(Operation *op, llvm::raw_ostream &fileOS);
void emitEventOp(Operation *op, llvm::raw_ostream &fileOS);
void emitMatmulOp(Operation *op, llvm::raw_ostream &fileOS);
void emitEwiseOp(Operation *op, llvm::raw_ostream &fileOS);
void emitUnaryOp(Operation *op, llvm::raw_ostream &fileOS);
void emitCastOp(Operation *op, llvm::raw_ostream &fileOS);
void emitReduceOp(Operation *op, llvm::raw_ostream &fileOS);

} // namespace eclipse
} // namespace mlir

#endif // ECLIPSE_TRANSFORMS_ECLIPSETOEASM_EMITHELPERS_H
