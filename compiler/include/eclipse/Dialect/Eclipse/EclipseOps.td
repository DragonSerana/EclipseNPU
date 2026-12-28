#ifndef ECLIPSE_OPS
#define ECLIPSE_OPS

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"

def Eclipse_Dialect : Dialect {
  let name = "eclipse";
  let summary = "Eclipse NPU Dialect (v0.3)";
  let cppNamespace = "::mlir::eclipse";
}

class Eclipse_Op<string mnemonic, list<Trait> traits = []>
    : Op<Eclipse_Dialect, mnemonic, traits>;

// Memory spaces (aligned with EclipseConstants.h):
//   0 = UB, 1 = DDR, 2 = L0A, 3 = L0B, 4 = L0C
def Eclipse_UBMemRef : ConfinedType<
    MemRefRankOf<[AnyTypeOf<[F16, F32]>], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 0">],
    "2D f16/f32 memref in UB", "::mlir::MemRefType">;

def Eclipse_UBFp16MemRef : ConfinedType<
    MemRefRankOf<[F16], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 0">],
    "2D f16 memref in UB", "::mlir::MemRefType">;

def Eclipse_UBIndexMemRef : ConfinedType<
    MemRefRankOf<[I32], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 0">],
    "2D i32 memref in UB", "::mlir::MemRefType">;

def Eclipse_UBTransferMemRef : ConfinedType<
    MemRefRankOf<[AnyTypeOf<[F16, F32, I32]>], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 0">],
    "2D f16/f32/i32 memref in UB", "::mlir::MemRefType">;

def Eclipse_DDRTransferMemRef : ConfinedType<
    MemRefRankOf<[AnyTypeOf<[F16, F32, I32]>], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 1">],
    "2D f16/f32/i32 memref in DDR", "::mlir::MemRefType">;

def Eclipse_L0AMemRef : ConfinedType<
    MemRefRankOf<[F16], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 2">],
    "2D f16 memref in L0A", "::mlir::MemRefType">;

def Eclipse_L0BMemRef : ConfinedType<
    MemRefRankOf<[F16], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 3">],
    "2D f16 memref in L0B", "::mlir::MemRefType">;

def Eclipse_L0CMemRef : ConfinedType<
    MemRefRankOf<[F32], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 4">],
    "2D f32 memref in L0C", "::mlir::MemRefType">;

def Eclipse_L0ABMemRef : ConfinedType<
    MemRefRankOf<[F16], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 2 || "
           "llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 3">],
    "2D f16 memref in L0A or L0B", "::mlir::MemRefType">;

def Eclipse_LocalLoadDstMemRef : ConfinedType<
    MemRefRankOf<[AnyTypeOf<[F16, F32, I32]>], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 0 || "
           "llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 2 || "
           "llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 3">],
    "2D memref in UB/L0A/L0B", "::mlir::MemRefType">;

def Eclipse_OnChipMemRef : ConfinedType<
    MemRefRankOf<[AnyTypeOf<[F16, F32, I32]>], [2]>,
    [CPred<"llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 0 || "
           "llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 2 || "
           "llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 3 || "
           "llvm::cast<::mlir::MemRefType>($_self).getMemorySpaceAsInt() == 4">],
    "2D memref in UB/L0A/L0B/L0C", "::mlir::MemRefType">;

// Enumerations
def Eclipse_EngineId_DMA : I32EnumAttrCase<"DMA", 0, "dma">;
def Eclipse_EngineId_MTE : I32EnumAttrCase<"MTE", 1, "mte">;
def Eclipse_EngineId_CUBE : I32EnumAttrCase<"CUBE", 2, "cube">;
def Eclipse_EngineId_VEC : I32EnumAttrCase<"VEC", 3, "vec">;
def Eclipse_EngineIdAttr : I32EnumAttr<"EngineId", "Eclipse engine id",
    [Eclipse_EngineId_DMA, Eclipse_EngineId_MTE,
     Eclipse_EngineId_CUBE, Eclipse_EngineId_VEC]> {
  let cppNamespace = "::mlir::eclipse";
}

def Eclipse_ReduceKind_MAX : I32EnumAttrCase<"MAX", 0, "max">;
def Eclipse_ReduceKind_SUM : I32EnumAttrCase<"SUM", 1, "sum">;
def Eclipse_ReduceKind_SQUARE_SUM : I32EnumAttrCase<"SQUARE_SUM", 2, "square_sum">;
def Eclipse_ReduceKind_ARGMAX : I32EnumAttrCase<"ARGMAX", 3, "argmax">;
def Eclipse_ReduceKindAttr : I32EnumAttr<"ReduceKind", "Eclipse reduce kind",
    [Eclipse_ReduceKind_MAX, Eclipse_ReduceKind_SUM, Eclipse_ReduceKind_SQUARE_SUM,
     Eclipse_ReduceKind_ARGMAX]> {
  let cppNamespace = "::mlir::eclipse";
}

// ============================================================================
// Control & sync ops
// ============================================================================
def Eclipse_SyncOp : Eclipse_Op<"sync"> {
  let summary = "Eclipse NPU global barrier";
  let arguments = (ins);
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict";
}

def Eclipse_SetEventOp : Eclipse_Op<"set_event"> {
  let summary = "Signal hardware event at tail of engine queue";
  let arguments = (ins Eclipse_EngineIdAttr:$engine, I32Attr:$event);
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "`engine` `=` $engine `,` `event` `=` $event attr-dict";
}

def Eclipse_WaitEventOp : Eclipse_Op<"wait_event"> {
  let summary = "Wait on hardware event at head of engine queue";
  let arguments = (ins Eclipse_EngineIdAttr:$engine, I32Attr:$event);
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "`engine` `=` $engine `,` `event` `=` $event attr-dict";
}

// ============================================================================
// DMA ops (byte-addressed 2D transfers)
// ============================================================================
def Eclipse_DmaLoadOp : Eclipse_Op<"dma_load"> {
  let summary = "Copy a 2D tile from DDR to UB/L0A/L0B";
  let arguments = (ins
    Eclipse_DDRTransferMemRef:$src,
    Eclipse_LocalLoadDstMemRef:$dst
  );
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "$dst `,` $src attr-dict `:` type($dst) `,` type($src)";
}

def Eclipse_DmaStoreOp : Eclipse_Op<"dma_store"> {
  let summary = "Copy a 2D tile from UB to DDR";
  let arguments = (ins
    Eclipse_UBTransferMemRef:$src,
    Eclipse_DDRTransferMemRef:$dst
  );
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "$dst `,` $src attr-dict `:` type($dst) `,` type($src)";
}

// ============================================================================
// MTE / Fixpipe ops
// ============================================================================
def Eclipse_MteLoadOp : Eclipse_Op<"mte_load"> {
  let summary = "Reorder ND fp16 tile from UB into 16x16 fractal L0A/L0B";
  let arguments = (ins
    Eclipse_UBFp16MemRef:$src,
    Eclipse_L0ABMemRef:$dst,
    DefaultValuedAttr<BoolAttr, "false">:$transpose
  );
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "$dst `,` $src attr-dict `:` type($dst) `,` type($src)";
}

def Eclipse_FixpipeStoreOp : Eclipse_Op<"fixpipe_store"> {
  let summary = "Write L0C fp32 fractal tile to UB (fp16/fp32, optional bias/relu)";
  let arguments = (ins
    Eclipse_L0CMemRef:$src,
    Eclipse_UBMemRef:$dst,
    Optional<Eclipse_UBMemRef>:$bias,
    DefaultValuedAttr<BoolAttr, "false">:$relu
  );
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "$dst `,` $src (`,` `bias` `=` $bias^)? attr-dict `:` type($dst) `,` type($src) (`,` type($bias)^)?";
}

// ============================================================================
// Cube op (L0A x L0B -> L0C, no transpose)
// ============================================================================
def Eclipse_MatmulOp : Eclipse_Op<"matmul"> {
  let summary = "Eclipse NPU L0 matrix multiply (fp16 -> fp32 L0C)";
  let arguments = (ins
    Eclipse_L0AMemRef:$lhs,
    Eclipse_L0BMemRef:$rhs,
    Eclipse_L0CMemRef:$dst,
    BoolAttr:$accumulate
  );
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "$lhs `,` $rhs `,` $dst attr-dict `:` type($lhs) `,` type($rhs) `,` type($dst)";
}

// ============================================================================
// VU ops (UB only, fp16 or fp32)
// ============================================================================
class Eclipse_EwiseOp<string mnemonic> : Eclipse_Op<mnemonic> {
  let arguments = (ins
    Eclipse_UBMemRef:$lhs,
    Optional<Eclipse_UBMemRef>:$rhs,
    Eclipse_UBMemRef:$dst,
    OptionalAttr<F32Attr>:$imm
  );
  let hasVerifier = 1;
  let assemblyFormat = "$lhs (`,` $rhs^)? `,` $dst attr-dict `:` type($lhs) (`,` type($rhs)^)? `,` type($dst)";
}

def Eclipse_EwiseAddOp : Eclipse_EwiseOp<"elementwise_add">;
def Eclipse_EwiseSubOp : Eclipse_EwiseOp<"elementwise_sub">;
def Eclipse_EwiseMulOp : Eclipse_EwiseOp<"elementwise_mul">;
def Eclipse_EwiseDivOp : Eclipse_EwiseOp<"elementwise_div">;

class Eclipse_UnaryOp<string mnemonic> : Eclipse_Op<mnemonic> {
  let arguments = (ins
    Eclipse_UBMemRef:$src,
    Eclipse_UBMemRef:$dst
  );
  let hasVerifier = 1;
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

def Eclipse_ReluOp  : Eclipse_UnaryOp<"relu">;
def Eclipse_ExpOp   : Eclipse_UnaryOp<"exp">;
def Eclipse_RsqrtOp : Eclipse_UnaryOp<"rsqrt">;
def Eclipse_RcpOp   : Eclipse_UnaryOp<"rcp">;

def Eclipse_ReduceOp : Eclipse_Op<"reduce"> {
  let summary = "Eclipse NPU row-wise reduction";
  let arguments = (ins
    Eclipse_UBMemRef:$src,
    Eclipse_UBMemRef:$dst,
    Optional<Eclipse_UBIndexMemRef>:$idx,
    Eclipse_ReduceKindAttr:$kind
  );
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "$src `,` $dst (`,` $idx^)? `{` `kind` `=` $kind `}` attr-dict `:` type($src) `,` type($dst) (`,` type($idx)^)?";
}

def Eclipse_CastOp : Eclipse_Op<"cast"> {
  let summary = "Eclipse NPU precision cast (fp16 <-> fp32 in UB)";
  let arguments = (ins
    Eclipse_UBMemRef:$src,
    Eclipse_UBMemRef:$dst
  );
  let results = (outs);
  let hasVerifier = 1;
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

// ============================================================================
// Fixed-address on-chip buffer declaration (UB / L0A / L0B / L0C)
// ============================================================================
def Eclipse_BufOp : Eclipse_Op<"buf"> {
  let summary = "Declare an on-chip buffer (UB/L0A/L0B/L0C) at a fixed address";
  let arguments = (ins I32Attr:$addr);
  let results = (outs Eclipse_OnChipMemRef:$buffer);
  let assemblyFormat = "custom<PrintHex>($addr) attr-dict `:` type($buffer)";
}

#endif // ECLIPSE_OPS
