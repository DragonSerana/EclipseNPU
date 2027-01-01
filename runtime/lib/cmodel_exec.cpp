// EclipseNPU v0.3 pure functional execution (no timing).
#include "cmodel.h"

#include "eclipse_assert.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace eclipse_runtime;

namespace {

struct ValueIndex {
  float value;
  uint32_t index;
};

float reduceMax(float a, float b) {
  if (std::isnan(a) || std::isnan(b))
    return std::numeric_limits<float>::quiet_NaN();
  if (a > b)
    return a;
  if (b > a)
    return b;
  if (a == 0.0f && b == 0.0f)
    return std::signbit(a) ? b : a; // +0.0 > -0.0
  return a;
}

ValueIndex reduceArgmax(const ValueIndex &a, const ValueIndex &b) {
  const float value = reduceMax(a.value, b.value);
  if (std::isnan(value))
    return {value, std::isnan(a.value) ? a.index : b.index};
  return {value, (a.value == value) ? a.index : b.index};
}

bool rangesOverlap(uint32_t a0, uint64_t aLen, uint32_t b0, uint64_t bLen) {
  uint64_t a1 = static_cast<uint64_t>(a0) + aLen;
  uint64_t b1 = static_cast<uint64_t>(b0) + bLen;
  return static_cast<uint64_t>(a0) < b1 && static_cast<uint64_t>(b0) < a1;
}

uint32_t addBaseChecked(const CModel &sim, uint32_t rawAddr, uint32_t flags) {
  uint32_t id = getBaseRegId(flags);
  uint64_t eff =
      static_cast<uint64_t>(rawAddr) + static_cast<uint64_t>(sim.baseReg(id));
  ECLIPSE_ASSERT(eff <= 0xFFFFFFFFull, "base + addr wrapped uint32");
  return static_cast<uint32_t>(eff);
}

void assertNoBase(uint32_t flags) {
  ECLIPSE_ASSERT(getBaseRegId(flags) == 0u,
                 "BASE_REG_ID must be 0 for this instruction");
}

void execDmaLoad(CModel &sim, const Instruction &inst) {
  const auto &p = inst.dma;
  uint32_t ddrAddr = addBaseChecked(sim, p.ddrAddr, inst.flags);
  ECLIPSE_ASSERT((p.localAddr % DMA_ALIGN_BYTES) == 0 &&
                     (ddrAddr % DMA_ALIGN_BYTES) == 0,
                 "DMA_LOAD: addresses must be 16-byte aligned");
  if (p.rows == 0 || p.rowBytes == 0)
    return;
  std::vector<uint8_t> rowBuf(p.rowBytes);
  for (uint32_t r = 0; r < p.rows; ++r) {
    uint32_t src = ddrAddr + r * p.srcStride;
    uint32_t dst = p.localAddr + r * p.dstStride;
    sim.readDDR(src, rowBuf.data(), p.rowBytes);
    std::memcpy(sim.localWritePtr(dst, p.rowBytes), rowBuf.data(), p.rowBytes);
  }
}

void execDmaStore(CModel &sim, const Instruction &inst) {
  const auto &p = inst.dma;
  uint32_t ddrAddr = addBaseChecked(sim, p.ddrAddr, inst.flags);
  ECLIPSE_ASSERT((p.localAddr % DMA_ALIGN_BYTES) == 0 &&
                     (ddrAddr % DMA_ALIGN_BYTES) == 0,
                 "DMA_STORE: addresses must be 16-byte aligned");
  if (p.rows == 0 || p.rowBytes == 0)
    return;
  for (uint32_t r = 0; r < p.rows; ++r) {
    uint32_t src = p.localAddr + r * p.srcStride;
    uint32_t dst = ddrAddr + r * p.dstStride;
    sim.writeDDR(dst, sim.ubPtr(src, p.rowBytes), p.rowBytes);
  }
}

void execMteLoad(CModel &sim, const Instruction &inst) {
  const auto &p = inst.mteLoad;
  ECLIPSE_ASSERT(getSrcDType(inst.flags) == DType::FP16,
                 "MTE_LOAD: only fp16 supported");
  uint32_t srcBase = addBaseChecked(sim, p.srcAddr, inst.flags);
  uint32_t srcStride = p.srcStride ? p.srcStride : p.cols * 2u;
  bool trans = (inst.flags & MTE_TRANSPOSE_16X16) != 0u;
  bool toL0A = (p.dstAddr >= L0A_BASE && p.dstAddr < L0A_BASE + L0A_SIZE);
  bool toL0B = (p.dstAddr >= L0B_BASE && p.dstAddr < L0B_BASE + L0B_SIZE);
  ECLIPSE_ASSERT(toL0A || toL0B, "MTE_LOAD: dstAddr must be in L0A or L0B");
  ECLIPSE_ASSERT((p.dstAddr % 32u) == 0,
                 "MTE_LOAD: dstAddr must be 32-byte aligned");

  if (toL0A) {
    uint32_t M = trans ? p.cols : p.rows;
    uint32_t K = trans ? p.rows : p.cols;
    uint32_t M1 = static_cast<uint32_t>(ceilDiv(M, CUBE_TILE));
    uint32_t K1 = static_cast<uint32_t>(ceilDiv(K, CUBE_TILE));
    uint32_t totalBytes = M1 * K1 * L0_FRACTAL_FP16_BYTES;
    sim.checkL0ARange(p.dstAddr, totalBytes);
    for (uint32_t m = 0; m < M1 * CUBE_TILE; ++m) {
      for (uint32_t k = 0; k < K1 * CUBE_TILE; ++k) {
        uint16_t val = 0u;
        if (m < M && k < K) {
          uint32_t srcRow = trans ? k : m;
          uint32_t srcCol = trans ? m : k;
          val =
              loadU16(sim.ubPtr(srcBase + srcRow * srcStride + srcCol * 2u, 2));
        }
        uint32_t dstA = fractalAddrL0A(p.dstAddr, m, k, K1);
        storeU16(sim.l0aPtr(dstA, 2), val);
      }
    }
  } else if (toL0B) {
    uint32_t K = trans ? p.cols : p.rows;
    uint32_t N = trans ? p.rows : p.cols;
    uint32_t K1 = static_cast<uint32_t>(ceilDiv(K, CUBE_TILE));
    uint32_t N1 = static_cast<uint32_t>(ceilDiv(N, CUBE_TILE));
    uint32_t totalBytes = K1 * N1 * L0_FRACTAL_FP16_BYTES;
    sim.checkL0BRange(p.dstAddr, totalBytes);
    for (uint32_t k = 0; k < K1 * CUBE_TILE; ++k) {
      for (uint32_t n = 0; n < N1 * CUBE_TILE; ++n) {
        uint16_t val = 0u;
        if (k < K && n < N) {
          uint32_t srcRow = trans ? n : k;
          uint32_t srcCol = trans ? k : n;
          val =
              loadU16(sim.ubPtr(srcBase + srcRow * srcStride + srcCol * 2u, 2));
        }
        uint32_t dstB = fractalAddrL0B(p.dstAddr, k, n, N1);
        storeU16(sim.l0bPtr(dstB, 2), val);
      }
    }
  }
}

void execFixpipeStore(CModel &sim, const Instruction &inst) {
  const auto &p = inst.fixpipe;
  ECLIPSE_ASSERT(getSrcDType(inst.flags) == DType::FP32,
                 "FIXPIPE_STORE: SRC_DTYPE must be FP32");
  DType dstDt = getDstDType(inst.flags);
  ECLIPSE_ASSERT(dstDt == DType::FP16 || dstDt == DType::FP32,
                 "FIXPIPE_STORE: dstDtype must be fp16 or fp32");
  uint32_t dstBase = addBaseChecked(sim, p.dstAddr, inst.flags);
  uint32_t dstElemBytes = dtypeBytes(dstDt);
  uint32_t dstStride = p.dstStride ? p.dstStride : p.cols * dstElemBytes;
  bool biasEn = (inst.flags & FIXPIPE_BIAS_EN) != 0u;
  bool reluEn = (inst.flags & FIXPIPE_RELU_EN) != 0u;
  DType biasDt = (inst.flags & FIXPIPE_BIAS_FP32) ? DType::FP32 : DType::FP16;
  uint32_t biasElemBytes = dtypeBytes(biasDt);

  uint32_t M = p.rows;
  uint32_t N = p.cols;
  uint32_t M1 = static_cast<uint32_t>(ceilDiv(M, CUBE_TILE));
  uint32_t N1 = static_cast<uint32_t>(ceilDiv(N, CUBE_TILE));
  ECLIPSE_ASSERT((p.srcAddr % 64u) == 0,
                 "FIXPIPE_STORE: srcAddr must be 64-byte aligned");
  sim.checkL0CRange(p.srcAddr, M1 * N1 * L0_FRACTAL_FP32_BYTES);

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      // L0C不是只有16*16这么大，因此需要传入N1,即元素所属的大块
      float v = loadF32(sim.l0cPtr(fractalAddrL0C(p.srcAddr, m, n, N1), 4));
      if (biasEn)
        v += sim.readUBElem(p.biasAddr + n * biasElemBytes, biasDt);
      if (reluEn && !std::isnan(v))
        v = (v > 0.0f) ? v : 0.0f;
      sim.writeUBElem(dstBase + m * dstStride + n * dstElemBytes, dstDt, v);
    }
  }
}

void execMatmul(CModel &sim, const Instruction &inst) {
  assertNoBase(inst.flags);
  const auto &p = inst.matmul;
  ECLIPSE_ASSERT(getSrcDType(inst.flags) == DType::FP16,
                 "MATMUL: only fp16 input supported");
  ECLIPSE_ASSERT((p.lhsAddr % 32u) == 0 && (p.rhsAddr % 32u) == 0 &&
                     (p.dstAddr % 64u) == 0,
                 "MATMUL: L0 alignment violated");

  uint32_t M = p.M, N = p.N, K = p.K;
  uint32_t M1 = static_cast<uint32_t>(ceilDiv(M, CUBE_TILE));
  uint32_t N1 = static_cast<uint32_t>(ceilDiv(N, CUBE_TILE));
  uint32_t K1 = static_cast<uint32_t>(ceilDiv(K, CUBE_TILE));
  uint32_t aBytes = M1 * K1 * L0_FRACTAL_FP16_BYTES;
  uint32_t bBytes = K1 * N1 * L0_FRACTAL_FP16_BYTES;
  uint32_t cBytes = M1 * N1 * L0_FRACTAL_FP32_BYTES;
  ECLIPSE_ASSERT(aBytes <= L0A_SIZE && bBytes <= L0B_SIZE && cBytes <= L0C_SIZE,
                 "MATMUL: padded tile exceeds 64 KiB L0 capacity");
  sim.checkL0ARange(p.lhsAddr, aBytes);
  sim.checkL0BRange(p.rhsAddr, bBytes);
  sim.checkL0CRange(p.dstAddr, cBytes);

  bool accMode = (inst.flags & MM_ACCUMULATE) != 0u;
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      uint32_t cAddr = fractalAddrL0C(p.dstAddr, m, n, N1);
      // Preload existing L0C fp32 value before accumulating k = 0..K-1
      float acc = accMode ? loadF32(sim.l0cPtr(cAddr, 4)) : 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        uint16_t ha =
            loadU16(sim.l0aPtr(fractalAddrL0A(p.lhsAddr, m, k, K1), 2));
        uint16_t hb =
            loadU16(sim.l0bPtr(fractalAddrL0B(p.rhsAddr, k, n, N1), 2));
        acc += fp16ToFp32(ha) * fp16ToFp32(hb);
      }
      storeF32(sim.l0cPtr(cAddr, 4), acc);
    }
  }
}

void execElementwise(CModel &sim, const Instruction &inst, OpCode op) {
  assertNoBase(inst.flags);
  const auto &p = inst.ewise;
  DType dt = getSrcDType(inst.flags);
  ECLIPSE_ASSERT(dt == DType::FP16 || dt == DType::FP32,
                 "ELEMENTWISE: only fp16/fp32 supported");
  ECLIPSE_ASSERT(getDstDType(inst.flags) == dt,
                 "ELEMENTWISE: src and dst dtype must match");
  uint32_t elemBytes = dtypeBytes(dt);
  uint32_t rows = p.rows;
  uint32_t cols = p.cols;
  uint64_t n = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  uint64_t ioBytes = n * elemBytes;
  ECLIPSE_ASSERT(cols != 0, "ELEMENTWISE: cols must be non-zero");

  bool immEn = (inst.flags & EWISE_IMM_EN) != 0u;
  if (p.dstAddr != p.lhsAddr) {
    ECLIPSE_ASSERT(
        !rangesOverlap(p.dstAddr, ioBytes, p.lhsAddr, ioBytes),
        "ELEMENTWISE: partial overlap between dst and lhs forbidden");
  }

  float immVal = 0.0f;
  if (immEn) {
    std::memcpy(&immVal, &p.rhsOrImm, sizeof(immVal));
  } else {
    ECLIPSE_ASSERT(p.rhsBlk != 0 && (cols % p.rhsBlk) == 0,
                   "ELEMENTWISE: rhsBlk must be >0 and divide cols");
    uint64_t rhsElems =
        (p.rhsStride == 0)
            ? static_cast<uint64_t>(p.rhsBlk)
            : (static_cast<uint64_t>(rows - 1) * p.rhsStride + p.rhsBlk);
    uint64_t rhsBytes = rhsElems * elemBytes;
    bool isNoBcast = (p.rhsBlk == cols && p.rhsStride == cols);
    if (rangesOverlap(p.dstAddr, ioBytes, p.rhsOrImm, rhsBytes)) {
      ECLIPSE_ASSERT(isNoBcast && p.dstAddr == p.rhsOrImm,
                     "ELEMENTWISE: illegal overlap between dst and rhs");
    }
  }

  bool useLut = sim.vuLutMode();
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      uint32_t idx = r * cols + c;
      float lhs = sim.readUBElem(p.lhsAddr + idx * elemBytes, dt);
      float rhs =
          immEn
              ? immVal
              : sim.readUBElem(p.rhsOrImm + (r * p.rhsStride + (c % p.rhsBlk)) *
                                                elemBytes,
                               dt);
      float res = 0.0f;
      switch (op) {
      case OpCode::ELEMENTWISE_ADD:
        res = lhs + rhs;
        break;
      case OpCode::ELEMENTWISE_SUB:
        res = lhs - rhs;
        break;
      case OpCode::ELEMENTWISE_MUL:
        res = lhs * rhs;
        break;
      case OpCode::ELEMENTWISE_DIV:
        res = useLut ? (lhs * CModel::rcpLut(rhs)) : (lhs / rhs);
        break;
      default:
        ECLIPSE_ASSERT(false, "invalid elementwise op");
      }
      sim.writeUBElem(p.dstAddr + idx * elemBytes, dt, res);
    }
  }
}

void execUnary(CModel &sim, const Instruction &inst, OpCode op) {
  assertNoBase(inst.flags);
  const auto &p = inst.unary;
  DType dt = getSrcDType(inst.flags);
  ECLIPSE_ASSERT(dt == DType::FP16 || dt == DType::FP32,
                 "UNARY: only fp16/fp32 supported");
  ECLIPSE_ASSERT(getDstDType(inst.flags) == dt,
                 "UNARY: src and dst dtype must match");
  uint32_t elemBytes = dtypeBytes(dt);
  bool useLut = sim.vuLutMode();
  for (uint32_t i = 0; i < p.n; ++i) {
    float x = sim.readUBElem(p.srcAddr + i * elemBytes, dt);
    float y = 0.0f;
    switch (op) {
    case OpCode::RELU:
      y = std::isnan(x) ? x : ((x > 0.0f) ? x : 0.0f);
      break;
    case OpCode::EXP:
      y = useLut ? CModel::expLut(x) : std::exp(x);
      break;
    case OpCode::RSQRT:
      y = useLut ? CModel::rsqrtLut(x) : (1.0f / std::sqrt(x));
      break;
    case OpCode::RCP:
      y = useLut ? CModel::rcpLut(x) : (1.0f / x);
      break;
    default:
      ECLIPSE_ASSERT(false, "invalid unary op");
    }
    sim.writeUBElem(p.dstAddr + i * elemBytes, dt, y);
  }
}

void execReduce(CModel &sim, const Instruction &inst) {
  assertNoBase(inst.flags);
  const auto &p = inst.reduce;
  ECLIPSE_ASSERT(p.rows != 0 && p.cols != 0,
                 "REDUCE: rows/cols must be non-zero");
  DType srcDt = getSrcDType(inst.flags);
  DType dstDt = getDstDType(inst.flags);
  ECLIPSE_ASSERT((srcDt == DType::FP16 || srcDt == DType::FP32) &&
                     (dstDt == DType::FP16 || dstDt == DType::FP32),
                 "REDUCE: only fp16/fp32 supported");
  uint32_t srcElemBytes = dtypeBytes(srcDt);
  uint32_t dstElemBytes = dtypeBytes(dstDt);
  ReduceKind kind = static_cast<ReduceKind>(p.kind);
  ECLIPSE_ASSERT((kind == ReduceKind::ARGMAX) == (p.idxAddr != 0u),
                 "REDUCE: idxAddr is only used by ARGMAX");

  switch (kind) {
  case ReduceKind::MAX:
    for (uint32_t r = 0; r < p.rows; ++r) {
      uint32_t row = p.srcAddr + r * p.cols * srcElemBytes;
      float m = sim.readUBElem(row, srcDt);
      for (uint32_t c = 1; c < p.cols; ++c)
        m = reduceMax(m, sim.readUBElem(row + c * srcElemBytes, srcDt));
      sim.writeUBElem(p.dstAddr + r * dstElemBytes, dstDt, m);
    }
    break;
  case ReduceKind::SUM:
  case ReduceKind::SQUARE_SUM: {
    bool sq = (kind == ReduceKind::SQUARE_SUM);
    for (uint32_t r = 0; r < p.rows; ++r) {
      uint32_t row = p.srcAddr + r * p.cols * srcElemBytes;
      float x0 = sim.readUBElem(row, srcDt);
      float s = sq ? (x0 * x0) : x0;
      for (uint32_t c = 1; c < p.cols; ++c) {
        float x = sim.readUBElem(row + c * srcElemBytes, srcDt);
        s += sq ? (x * x) : x;
      }
      sim.writeUBElem(p.dstAddr + r * dstElemBytes, dstDt, s);
    }
    break;
  }
  case ReduceKind::ARGMAX:
    for (uint32_t r = 0; r < p.rows; ++r) {
      uint32_t row = p.srcAddr + r * p.cols * srcElemBytes;
      ValueIndex best{sim.readUBElem(row, srcDt), 0u};
      for (uint32_t c = 1; c < p.cols; ++c) {
        best = reduceArgmax(
            best, ValueIndex{sim.readUBElem(row + c * srcElemBytes, srcDt), c});
      }
      sim.writeUBElem(p.dstAddr + r * dstElemBytes, dstDt, best.value);
      storeU32(sim.ubPtr(p.idxAddr + r * 4u, 4), best.index);
    }
    break;
  default:
    ECLIPSE_ASSERT(false, "REDUCE: unsupported kind");
  }
}

void execCast(CModel &sim, const Instruction &inst) {
  assertNoBase(inst.flags);
  const auto &p = inst.unary;
  DType srcDt = getSrcDType(inst.flags);
  DType dstDt = getDstDType(inst.flags);
  ECLIPSE_ASSERT((srcDt == DType::FP16 && dstDt == DType::FP32) ||
                     (srcDt == DType::FP32 && dstDt == DType::FP16),
                 "CAST: only fp16<->fp32 supported");
  uint32_t srcBytes = dtypeBytes(srcDt);
  uint32_t dstBytes = dtypeBytes(dstDt);
  ECLIPSE_ASSERT(
      !rangesOverlap(p.dstAddr, static_cast<uint64_t>(p.n) * dstBytes,
                     p.srcAddr, static_cast<uint64_t>(p.n) * srcBytes),
      "CAST: src and dst must not overlap");
  for (uint32_t i = 0; i < p.n; ++i) {
    float v = sim.readUBElem(p.srcAddr + i * srcBytes, srcDt);
    sim.writeUBElem(p.dstAddr + i * dstBytes, dstDt, v);
  }
}

} // namespace

void CModel::exec(const Instruction &inst) {
  OpCode op = static_cast<OpCode>(inst.opcode);
  switch (op) {
  case OpCode::NOP:
  case OpCode::SYNC:
    break;
  case OpCode::HALT:
    halted_ = 1u;
    break;
  case OpCode::SET_EVENT: {
    uint32_t id = inst.event.eventId;
    ECLIPSE_ASSERT(inst.event.engine < 4u && id < NUM_EVENTS,
                   "SET_EVENT: invalid engine/eventId");
    ECLIPSE_ASSERT(eventState(id) == 0u,
                   "SET_EVENT: event already set (unconsumed)");
    setEventState(id, 1u);
    break;
  }
  case OpCode::WAIT_EVENT: {
    uint32_t id = inst.event.eventId;
    ECLIPSE_ASSERT(inst.event.engine < 4u && id < NUM_EVENTS,
                   "WAIT_EVENT: invalid engine/eventId");
    ECLIPSE_ASSERT(eventState(id) == 1u,
                   "WAIT_EVENT: waiting on unset event (deadlock)");
    setEventState(id, 0u);
    break;
  }
  case OpCode::DMA_LOAD:
    execDmaLoad(*this, inst);
    break;
  case OpCode::DMA_STORE:
    execDmaStore(*this, inst);
    break;
  case OpCode::MTE_LOAD:
    execMteLoad(*this, inst);
    break;
  case OpCode::FIXPIPE_STORE:
    execFixpipeStore(*this, inst);
    break;
  case OpCode::MATMUL:
    execMatmul(*this, inst);
    break;
  case OpCode::ELEMENTWISE_ADD:
  case OpCode::ELEMENTWISE_SUB:
  case OpCode::ELEMENTWISE_MUL:
  case OpCode::ELEMENTWISE_DIV:
    execElementwise(*this, inst, op);
    break;
  case OpCode::RELU:
  case OpCode::EXP:
  case OpCode::RSQRT:
  case OpCode::RCP:
    execUnary(*this, inst, op);
    break;
  case OpCode::REDUCE:
    execReduce(*this, inst);
    break;
  case OpCode::CAST:
    execCast(*this, inst);
    break;
  default:
    ECLIPSE_ASSERT(false, "CModel::exec: unknown opcode");
  }
}
