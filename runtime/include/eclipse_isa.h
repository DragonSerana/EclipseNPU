#ifndef ECLIPSE_ISA_H
#define ECLIPSE_ISA_H

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace eclipse_runtime {

// ============================================================================
// On-chip scratchpad address map (v0.3, total 704 KiB)
// ============================================================================
constexpr uint32_t UB_BASE = 0x10000000;
constexpr uint32_t UB_SIZE = 0x00080000;  // 512 KiB
constexpr uint32_t L0A_BASE = 0x10080000; // 64 KiB
constexpr uint32_t L0A_SIZE = 0x00010000;
constexpr uint32_t L0B_BASE = 0x10090000; // 64 KiB
constexpr uint32_t L0B_SIZE = 0x00010000;
constexpr uint32_t L0C_BASE = 0x100A0000; // 64 KiB (fp32 accumulator)
constexpr uint32_t L0C_SIZE = 0x00010000;

// Hardware geometry & bus constants
// UB和L0C
// 4Byte为了存放fp32,UBbank较大的原因是不同引擎，访问bank不一致，就能并行
constexpr uint32_t UB_NUM_BANKS = 32;
constexpr uint32_t UB_BANK_BYTES = 4;
constexpr uint32_t L0A_NUM_BANKS = 16;
constexpr uint32_t L0A_BANK_BYTES = 2;
constexpr uint32_t L0B_NUM_BANKS = 16;
constexpr uint32_t L0B_BANK_BYTES = 2;
constexpr uint32_t L0C_NUM_BANKS = 16;
constexpr uint32_t L0C_BANK_BYTES = 4;

constexpr uint32_t DMA_ALIGN_BYTES = 16; // DMA地址对齐
constexpr uint32_t DMA_BURST_BYTES = 16; // DMA突发单位
constexpr uint32_t DDR_BUS_BYTES = 32;   // DDR物理数据总线宽度，即两次突发
constexpr uint32_t CUBE_TILE = 16;       // Cube单元宽度
constexpr uint32_t L0_FRACTAL_FP16_BYTES = CUBE_TILE * CUBE_TILE * 2;
constexpr uint32_t L0_FRACTAL_FP32_BYTES = CUBE_TILE * CUBE_TILE * 4;
constexpr uint32_t NUM_BASE_REGS =
    8; // 用来存放形同指令，不同地址的寄存器，比如decode/layer
constexpr uint32_t NUM_EVENTS = 8;  // 信号灯数量
constexpr uint32_t QUEUE_DEPTH = 4; // 队列深度：DMA_Q、MTE_Q、CUBE_Q、VEC_Q
constexpr uint32_t INSN_BYTES = 32; // 指令长度

// ============================================================================
// DDR static partitions (2 GiB: 0x40000000 .. 0xC0000000)
// NOTE: Keep plain decimal/hex expressions (no digit separators) so
// tools/plan_ddr_layout.py can parse these constants directly.
// ============================================================================
constexpr uint32_t DDR_ADDR = 0x40000000;
constexpr uint32_t DDR_SIZE = 0x80000000;

constexpr uint32_t DDR_CMD_BASE = DDR_ADDR;
constexpr uint32_t DDR_CMD_SIZE = 0x01000000;
constexpr uint32_t DDR_WEIGHT_BASE = DDR_CMD_BASE + DDR_CMD_SIZE;
constexpr uint32_t DDR_WEIGHT_SIZE = 0x3C000000;
constexpr uint32_t DDR_KV_BASE = DDR_WEIGHT_BASE + DDR_WEIGHT_SIZE;
constexpr uint32_t DDR_KV_SIZE = 0x03000000;
constexpr uint32_t DDR_ACT_BASE = DDR_KV_BASE + DDR_KV_SIZE;
constexpr uint32_t DDR_ACT_SIZE = DDR_SIZE - (DDR_ACT_BASE - DDR_ADDR);
constexpr uint32_t DDR_ALIGN_BYTES = 0x1000;

inline uint32_t alignUpDDR(uint64_t bytes) {
  uint64_t aligned =
      (bytes + DDR_ALIGN_BYTES - 1) / DDR_ALIGN_BYTES * DDR_ALIGN_BYTES;
  return static_cast<uint32_t>(aligned < DDR_ALIGN_BYTES ? DDR_ALIGN_BYTES
                                                         : aligned);
}

static_assert(static_cast<uint64_t>(DDR_ADDR) + DDR_SIZE <= 0xFFFFFFFFull,
              "DDR range upper bound overflows uint32.");
static_assert(static_cast<uint64_t>(DDR_ACT_BASE) + DDR_ACT_SIZE ==
                  static_cast<uint64_t>(DDR_ADDR) + DDR_SIZE,
              "DDR static partitions must cover the full DDR range.");
static_assert(UB_BASE + UB_SIZE == L0A_BASE,
              "UB must be immediately followed by L0A.");
static_assert(L0A_BASE + L0A_SIZE == L0B_BASE,
              "L0A must be immediately followed by L0B.");
static_assert(L0B_BASE + L0B_SIZE == L0C_BASE,
              "L0B must be immediately followed by L0C.");

// ============================================================================
// Basic enumerations (uint32_t backed, no bool in hardware structs)
// ============================================================================
enum class DType : uint32_t {
  FP16 = 0,
  BF16 = 1,
  FP32 = 2,
  INT8 = 3,
};

enum class EngineId : uint32_t {
  DMA = 0,
  MTE = 1,
  CUBE = 2,
  VEC = 3,
};

enum class ReduceKind : uint32_t {
  MAX = 0,
  SUM = 1,
  SQUARE_SUM = 2,
  ARGMAX = 3,
};

// 20 grouped opcodes (high nibble selects engine group)
enum class OpCode : uint32_t {
  // Control (0x0x)
  NOP = 0x00,
  SYNC = 0x01,
  SET_EVENT = 0x02,
  WAIT_EVENT = 0x03,
  HALT = 0x04,

  // DMA (0x1x)
  DMA_LOAD = 0x10,
  DMA_STORE = 0x11,

  // MTE / Fixpipe (0x2x)
  MTE_LOAD = 0x20,
  FIXPIPE_STORE = 0x21,

  // Cube (0x3x)
  MATMUL = 0x30,

  // VU (0x4x)
  ELEMENTWISE_ADD = 0x40,
  ELEMENTWISE_SUB = 0x41,
  ELEMENTWISE_MUL = 0x42,
  ELEMENTWISE_DIV = 0x43,
  RELU = 0x44,
  EXP = 0x45,
  RSQRT = 0x46,
  RCP = 0x47,
  REDUCE = 0x48,
  CAST = 0x49,
};

// ============================================================================
// Instruction flags bit layout (+0x04, uint32_t)
// ============================================================================
// 寄存器bit定义
constexpr uint32_t FLAGS_SRC_DTYPE_SHIFT = 0u;
constexpr uint32_t FLAGS_SRC_DTYPE_MASK = 0x3u << FLAGS_SRC_DTYPE_SHIFT;
constexpr uint32_t FLAGS_DST_DTYPE_SHIFT = 2u;
constexpr uint32_t FLAGS_DST_DTYPE_MASK = 0x3u << FLAGS_DST_DTYPE_SHIFT;
constexpr uint32_t FLAGS_BASE_REG_SHIFT = 4u;
constexpr uint32_t FLAGS_BASE_REG_MASK = 0x7u << FLAGS_BASE_REG_SHIFT;
constexpr uint32_t FLAGS_RSVD_7_MASK = 1u << 7;
constexpr uint32_t FLAGS_OP_SHIFT = 8u;
constexpr uint32_t FLAGS_OP_MASK = 0xFFu << FLAGS_OP_SHIFT;
constexpr uint32_t FLAGS_RSVD_HI_MASK = 0xFFFF0000u;

// Per-instruction OP_FLAGS (bits [15:8])
constexpr uint32_t MM_ACCUMULATE = 1u << 8;
constexpr uint32_t MTE_TRANSPOSE_16X16 = 1u << 8;
constexpr uint32_t FIXPIPE_BIAS_EN = 1u << 8;
constexpr uint32_t FIXPIPE_RELU_EN = 1u << 9;
constexpr uint32_t FIXPIPE_BIAS_FP32 = 1u << 10;
// rhs立即数标志，表示rhsOrImm是rhs的地址，还是浮点立即数
constexpr uint32_t EWISE_IMM_EN = 1u << 8;

constexpr uint32_t packFlags(DType srcDType, DType dstDType = DType::FP16,
                             uint32_t baseRegId = 0u, uint32_t opFlags = 0u) {
  return ((static_cast<uint32_t>(srcDType) & 0x3u) << FLAGS_SRC_DTYPE_SHIFT) |
         ((static_cast<uint32_t>(dstDType) & 0x3u) << FLAGS_DST_DTYPE_SHIFT) |
         ((baseRegId & 0x7u) << FLAGS_BASE_REG_SHIFT) |
         (opFlags & FLAGS_OP_MASK);
}

constexpr DType getSrcDType(uint32_t flags) {
  return static_cast<DType>((flags & FLAGS_SRC_DTYPE_MASK) >>
                            FLAGS_SRC_DTYPE_SHIFT);
}

constexpr DType getDstDType(uint32_t flags) {
  return static_cast<DType>((flags & FLAGS_DST_DTYPE_MASK) >>
                            FLAGS_DST_DTYPE_SHIFT);
}

constexpr uint32_t getBaseRegId(uint32_t flags) {
  return (flags & FLAGS_BASE_REG_MASK) >> FLAGS_BASE_REG_SHIFT;
}

constexpr uint32_t dtypeBytes(DType dt) {
  return dt == DType::FP32 ? 4u : (dt == DType::INT8 ? 1u : 2u);
}

constexpr uint32_t opcodeGroup(OpCode op) {
  return (static_cast<uint32_t>(op) >> 4) & 0xFu;
}

// ============================================================================
// Fixed 32-byte instruction packet (8 x uint32_t, little-endian)
// ============================================================================
struct RawPayload {
  uint32_t w[6];
};

struct DmaPayload {
  uint32_t localAddr; // L0/UB地址
  uint32_t ddrAddr;   // DDR源地址
  uint32_t rows;      // 行数
  uint32_t rowBytes;  // 每行的byte数，DMA只需要确认要搬运的Byte就好
  uint32_t srcStride;
  uint32_t dstStride;
};

struct MteLoadPayload {
  uint32_t dstAddr;
  uint32_t srcAddr;
  uint32_t rows;
  uint32_t cols;
  uint32_t srcStride; // srcStride为0, 默认是紧密排布
  uint32_t reserved;  // L0必定为块状，无需stride
};

struct FixpipePayload {
  uint32_t dstAddr;
  uint32_t srcAddr;
  uint32_t biasAddr;
  uint32_t rows;
  uint32_t cols;
  uint32_t dstStride;
};

struct MatmulPayload {
  uint32_t dstAddr;
  uint32_t lhsAddr;
  uint32_t rhsAddr;
  uint32_t M;
  uint32_t N;
  uint32_t K;
};

struct EwisePayload {
  uint32_t dstAddr;
  uint32_t lhsAddr;
  uint32_t rhsOrImm;
  uint16_t rows;
  uint16_t cols;
  uint16_t rhsBlk;
  uint16_t rhsStride;
  uint32_t reserved;
};

// Shared by RELU / EXP / RSQRT / RCP / CAST
struct UnaryPayload {
  uint32_t dstAddr;
  uint32_t srcAddr;
  uint32_t n;
  uint32_t rsvd0;
  uint32_t rsvd1;
  uint32_t rsvd2;
};

struct ReducePayload {
  uint32_t dstAddr;
  uint32_t idxAddr;
  uint32_t srcAddr;
  uint32_t rows;
  uint32_t cols;
  uint32_t kind;
};

struct EventPayload {
  uint32_t engine;
  uint32_t eventId;
  uint32_t rsvd[4];
};

struct alignas(32) Instruction {
  uint32_t opcode; // +0x00
  uint32_t flags;  // +0x04
  union {
    RawPayload raw;
    DmaPayload dma;
    MteLoadPayload mteLoad;
    FixpipePayload fixpipe;
    MatmulPayload matmul;
    EwisePayload ewise;
    UnaryPayload unary;
    ReducePayload reduce;
    EventPayload event;
  };
};

// Layout locks (must mirror rtl/common/eclipse_pkg.sv bit-for-bit)
static_assert(sizeof(Instruction) == INSN_BYTES,
              "Instruction packet must be 32 bytes.");
static_assert(alignof(Instruction) == INSN_BYTES,
              "Instruction packet must be 32-byte aligned.");
static_assert(std::is_standard_layout_v<Instruction>,
              "Instruction must be standard-layout.");
static_assert(std::is_trivially_copyable_v<Instruction>,
              "Instruction must be trivially copyable.");
static_assert(offsetof(Instruction, opcode) == 0, "opcode must be at +0x00.");
static_assert(offsetof(Instruction, flags) == 4, "flags must be at +0x04.");
static_assert(offsetof(Instruction, raw) == 8, "payload must start at +0x08.");

static_assert(sizeof(RawPayload) == 24, "RawPayload must be 24 bytes.");
static_assert(sizeof(DmaPayload) == 24, "DmaPayload must be 24 bytes.");
static_assert(sizeof(MteLoadPayload) == 24, "MteLoadPayload must be 24 bytes.");
static_assert(sizeof(FixpipePayload) == 24, "FixpipePayload must be 24 bytes.");
static_assert(sizeof(MatmulPayload) == 24, "MatmulPayload must be 24 bytes.");
static_assert(sizeof(EwisePayload) == 24, "EwisePayload must be 24 bytes.");
static_assert(sizeof(UnaryPayload) == 24, "UnaryPayload must be 24 bytes.");
static_assert(sizeof(ReducePayload) == 24, "ReducePayload must be 24 bytes.");
static_assert(sizeof(EventPayload) == 24, "EventPayload must be 24 bytes.");

static_assert(offsetof(DmaPayload, localAddr) == 0);
static_assert(offsetof(DmaPayload, ddrAddr) == 4);
static_assert(offsetof(DmaPayload, rows) == 8);
static_assert(offsetof(DmaPayload, rowBytes) == 12);
static_assert(offsetof(DmaPayload, srcStride) == 16);
static_assert(offsetof(DmaPayload, dstStride) == 20);

static_assert(offsetof(MteLoadPayload, dstAddr) == 0);
static_assert(offsetof(MteLoadPayload, srcAddr) == 4);
static_assert(offsetof(MteLoadPayload, rows) == 8);
static_assert(offsetof(MteLoadPayload, cols) == 12);
static_assert(offsetof(MteLoadPayload, srcStride) == 16);
static_assert(offsetof(MteLoadPayload, reserved) == 20);

static_assert(offsetof(FixpipePayload, dstAddr) == 0);
static_assert(offsetof(FixpipePayload, srcAddr) == 4);
static_assert(offsetof(FixpipePayload, biasAddr) == 8);
static_assert(offsetof(FixpipePayload, rows) == 12);
static_assert(offsetof(FixpipePayload, cols) == 16);
static_assert(offsetof(FixpipePayload, dstStride) == 20);

static_assert(offsetof(MatmulPayload, dstAddr) == 0);
static_assert(offsetof(MatmulPayload, lhsAddr) == 4);
static_assert(offsetof(MatmulPayload, rhsAddr) == 8);
static_assert(offsetof(MatmulPayload, M) == 12);
static_assert(offsetof(MatmulPayload, N) == 16);
static_assert(offsetof(MatmulPayload, K) == 20);

static_assert(offsetof(EwisePayload, dstAddr) == 0);
static_assert(offsetof(EwisePayload, lhsAddr) == 4);
static_assert(offsetof(EwisePayload, rhsOrImm) == 8);
static_assert(offsetof(EwisePayload, rows) == 12);
static_assert(offsetof(EwisePayload, cols) == 14);
static_assert(offsetof(EwisePayload, rhsBlk) == 16);
static_assert(offsetof(EwisePayload, rhsStride) == 18);
static_assert(offsetof(EwisePayload, reserved) == 20);

static_assert(offsetof(UnaryPayload, dstAddr) == 0);
static_assert(offsetof(UnaryPayload, srcAddr) == 4);
static_assert(offsetof(UnaryPayload, n) == 8);
static_assert(offsetof(UnaryPayload, rsvd0) == 12);
static_assert(offsetof(UnaryPayload, rsvd1) == 16);
static_assert(offsetof(UnaryPayload, rsvd2) == 20);

static_assert(offsetof(ReducePayload, dstAddr) == 0);
static_assert(offsetof(ReducePayload, idxAddr) == 4);
static_assert(offsetof(ReducePayload, srcAddr) == 8);
static_assert(offsetof(ReducePayload, rows) == 12);
static_assert(offsetof(ReducePayload, cols) == 16);
static_assert(offsetof(ReducePayload, kind) == 20);

static_assert(offsetof(EventPayload, engine) == 0);
static_assert(offsetof(EventPayload, eventId) == 4);
static_assert(offsetof(EventPayload, rsvd) == 8);

} // namespace eclipse_runtime

#endif
