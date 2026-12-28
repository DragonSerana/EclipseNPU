// EclipseNPU v0.3 单指令资源与时序估算（依据 docs/spec/hardware.md §3）
#include "simulator.h"

#include <algorithm>
#include <cstdint>

namespace eclipse_runtime {

namespace {

constexpr uint64_t kDdrReadLat = 40;
constexpr uint64_t kDdrWriteLat = 20;
constexpr uint64_t kDdrMaxInflight = 16;
constexpr uint64_t kDdrBurstsPerCycle = 2; // 32B/拍 = 2 x 16B
constexpr uint64_t kMteBytesPerCycle = 64;
constexpr uint64_t kCubeDrainCycles = 6;
constexpr uint64_t kCubeL0cCycles = 16;

uint64_t countRowBursts(uint32_t startAddr, uint32_t rowBytes) {
  if (rowBytes == 0)
    return 0;
  uint64_t b0 = startAddr / DMA_BURST_BYTES;
  uint64_t b1 =
      (static_cast<uint64_t>(startAddr) + rowBytes - 1u) / DMA_BURST_BYTES;
  return b1 - b0 + 1u;
}

OpTiming timingDma(const Instruction &inst, bool isLoad) {
  OpTiming t{};
  const auto &p = inst.dma;
  if (p.rows == 0 || p.rowBytes == 0)
    return t;

  uint64_t totalBursts = 0;
  uint32_t stride = isLoad ? p.srcStride : p.dstStride;
  for (uint32_t r = 0; r < p.rows; ++r) {
    uint32_t addr = p.ddrAddr + r * stride;
    totalBursts += countRowBursts(addr, p.rowBytes);
  }
  uint64_t useful = static_cast<uint64_t>(p.rows) * p.rowBytes;
  uint64_t burstBytes = totalBursts * DMA_BURST_BYTES;
  uint64_t busCycles = ceilDiv(totalBursts, kDdrBurstsPerCycle);
  uint64_t lat = isLoad ? kDdrReadLat : kDdrWriteLat;

  // 在飞窗口停顿解析估算：当突发数超过 16 且延迟大于发满窗口 (8 拍) 时产生
  uint64_t inflightStall = 0;
  if (totalBursts > kDdrMaxInflight) {
    uint64_t windows = ceilDiv(totalBursts, kDdrMaxInflight) - 1u;
    uint64_t issuePerWin = kDdrMaxInflight / kDdrBurstsPerCycle; // 8 cycles
    if (lat > issuePerWin)
      inflightStall = windows * (lat - issuePerWin);
  }

  t.ddrBursts = totalBursts;
  t.ddrLatency = lat;
  t.ddrInflightStall = inflightStall;
  t.duration = busCycles + lat + inflightStall;
  t.dmaBytesUseful = useful;
  t.dmaBytesBurst = burstBytes;
  // DMA_LOAD 若直接写 L0A/L0B 不碰 UB
  bool touchesUb =
      !isLoad || (p.localAddr >= UB_BASE && p.localAddr < UB_BASE + UB_SIZE);
  if (touchesUb) {
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(busCycles);
    t.ubBanksPerCycle = 8u; // 32B/拍 ÷ 4B/Bank
  }
  return t;
}

} // namespace

OpTiming estimateOpTiming(const Instruction &inst) {
  OpTiming t{};
  OpCode op = static_cast<OpCode>(inst.opcode);
  DType srcDt = getSrcDType(inst.flags);
  DType dstDt = getDstDType(inst.flags);

  switch (op) {
  case OpCode::NOP:
  case OpCode::SYNC:
  case OpCode::HALT:
  case OpCode::SET_EVENT:
  case OpCode::WAIT_EVENT:
    return t;

  case OpCode::DMA_LOAD:
    return timingDma(inst, true);
  case OpCode::DMA_STORE:
    return timingDma(inst, false);

  case OpCode::MTE_LOAD: {
    const auto &p = inst.mteLoad;
    uint64_t M1 = ceilDiv(p.rows, CUBE_TILE);
    uint64_t K1 = ceilDiv(p.cols, CUBE_TILE);
    uint64_t bytes = M1 * K1 * CUBE_TILE * CUBE_TILE * 2u;
    uint64_t cyc = std::max<uint64_t>(1, ceilDiv(bytes, kMteBytesPerCycle) + 2);
    t.duration = cyc;
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(ceilDiv(bytes, kMteBytesPerCycle));
    t.ubBanksPerCycle = 16u; // 64B/拍 ÷ 4B/Bank
    return t;
  }

  case OpCode::FIXPIPE_STORE: {
    const auto &p = inst.fixpipe;
    uint64_t M1 = ceilDiv(p.rows, CUBE_TILE);
    uint64_t N1 = ceilDiv(p.cols, CUBE_TILE);
    uint64_t l0cBytes = M1 * N1 * CUBE_TILE * CUBE_TILE * 4u;
    uint64_t outBytes =
        static_cast<uint64_t>(p.rows) * p.cols * dtypeBytes(dstDt);
    uint64_t pipe = ceilDiv(std::max(l0cBytes, outBytes), kMteBytesPerCycle);
    uint64_t overhead = 4u + ((inst.flags & FIXPIPE_BIAS_EN) ? 2u : 0u);
    t.duration = pipe + overhead;
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(std::max<uint64_t>(1, pipe));
    t.ubBanksPerCycle = 16u;
    return t;
  }

  case OpCode::MATMUL: {
    const auto &p = inst.matmul;
    uint64_t mTiles = ceilDiv(p.M, CUBE_TILE);
    uint64_t nTiles = ceilDiv(p.N, CUBE_TILE);
    uint64_t numTiles = mTiles * nTiles;
    uint64_t preload = (inst.flags & MM_ACCUMULATE) ? kCubeL0cCycles : 0u;
    uint64_t perTile = preload + p.K + kCubeDrainCycles + kCubeL0cCycles;
    t.duration = numTiles * perTile;
    t.macActiveOps = static_cast<uint64_t>(p.M) * p.N * p.K;
    t.macTotalSlots = numTiles * CUBE_TILE * CUBE_TILE * p.K;
    return t;
  }

  case OpCode::ELEMENTWISE_ADD:
  case OpCode::ELEMENTWISE_SUB:
  case OpCode::ELEMENTWISE_MUL:
  case OpCode::ELEMENTWISE_DIV: {
    const auto &p = inst.ewise;
    uint64_t n = static_cast<uint64_t>(p.rows) * p.cols;
    bool isFp32 = (srcDt == DType::FP32);
    bool isDiv = (op == OpCode::ELEMENTWISE_DIV);
    uint64_t thr = isDiv ? (isFp32 ? 4u : 8u) : (isFp32 ? 8u : 16u);
    uint64_t pipe = isDiv ? 10u : 4u;
    uint64_t body = ceilDiv(n, thr);
    t.duration = body + pipe;
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(body);
    t.ubBanksPerCycle = isDiv ? 8u : 16u;
    return t;
  }

  case OpCode::RELU: {
    uint64_t thr = (srcDt == DType::FP32) ? 8u : 16u;
    uint64_t body = ceilDiv(inst.unary.n, thr);
    t.duration = body + 2u;
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(body);
    t.ubBanksPerCycle = 16u;
    return t;
  }

  case OpCode::EXP:
  case OpCode::RSQRT:
  case OpCode::RCP: {
    uint64_t thr = (srcDt == DType::FP32) ? 4u : 8u;
    uint64_t pipe = (op == OpCode::EXP) ? 8u : 10u;
    uint64_t body = ceilDiv(inst.unary.n, thr);
    t.duration = body + pipe;
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(body);
    t.ubBanksPerCycle = 8u;
    return t;
  }

  case OpCode::CAST: {
    uint64_t thr = 8u; // 16 fp16 -> 8x2 or 8 fp32 -> 8 fp16 (32B write limit)
    uint64_t body = ceilDiv(inst.unary.n, thr);
    t.duration = body + 2u;
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(body);
    t.ubBanksPerCycle = 12u;
    return t;
  }

  case OpCode::REDUCE: {
    const auto &p = inst.reduce;
    uint64_t thr = (srcDt == DType::FP32) ? 8u : 16u;
    uint64_t body = static_cast<uint64_t>(p.rows) * ceilDiv(p.cols, thr);
    uint64_t tree = static_cast<uint64_t>(p.rows) * 6u; // 4-level tree + 2
    t.duration = body + tree;
    t.touchesUB = 1u;
    t.ubActiveCycles = static_cast<uint32_t>(body);
    t.ubBanksPerCycle = 16u;
    return t;
  }
  }
  return t;
}

} // namespace eclipse_runtime
