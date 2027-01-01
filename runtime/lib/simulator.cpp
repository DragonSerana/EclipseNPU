#include "simulator.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>

namespace eclipse_runtime {

namespace {

int engineIndexOf(OpCode op) {
  switch (op) {
  case OpCode::DMA_LOAD:
  case OpCode::DMA_STORE:
    return 0; // DMA
  case OpCode::MTE_LOAD:
  case OpCode::FIXPIPE_STORE:
    return 1; // MTE
  case OpCode::MATMUL:
    return 2; // CUBE
  case OpCode::ELEMENTWISE_ADD:
  case OpCode::ELEMENTWISE_SUB:
  case OpCode::ELEMENTWISE_MUL:
  case OpCode::ELEMENTWISE_DIV:
  case OpCode::RELU:
  case OpCode::EXP:
  case OpCode::RSQRT:
  case OpCode::RCP:
  case OpCode::REDUCE:
  case OpCode::CAST:
    return 3; // VEC
  default:
    return -1;
  }
}

uint64_t overlapLen(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
  uint64_t lo = std::max(a0, b0);
  uint64_t hi = std::min(a1, b1);
  return (hi > lo) ? (hi - lo) : 0u;
}

struct UbWindow {
  uint64_t start;
  uint64_t end;
  uint32_t banksPerCycle;
  int prio; // 0=DMA(highest), 1=MTE, 2=VU(lowest)
};

} // namespace

Simulator::Simulator(const SimConfig &cfg) : cfg_(cfg) {
  cmodel_.setVuLutMode(cfg.vuLut != 0u);
}

void Simulator::setConfig(const SimConfig &cfg) {
  cfg_ = cfg;
  cmodel_.setVuLutMode(cfg.vuLut != 0u);
}

void Simulator::setBaseReg(uint32_t id, uint32_t value) {
  cmodel_.setBaseReg(id, value);
}

uint32_t Simulator::baseReg(uint32_t id) const { return cmodel_.baseReg(id); }

void Simulator::writeDDR(uint32_t addr, const void *buffer, size_t size) {
  cmodel_.writeDDR(addr, buffer, size);
}

void Simulator::readDDR(uint32_t addr, void *buffer, size_t size) const {
  cmodel_.readDDR(addr, buffer, size);
}

void Simulator::push(const Instruction &inst) { queue_.push_back(inst); }

void Simulator::run() {
  if (queue_.empty())
    return;

  // 4 引擎各自可用时刻 + 事件就绪时刻 + 共享 DDR 总线可用时刻
  std::array<uint64_t, 4> engFree{};
  std::array<uint64_t, 4> engQueueWait{}; // 模拟深度 4 的发射队列阻塞
  std::array<std::deque<uint64_t>, 4> engSlotEnd;
  std::array<uint64_t, NUM_EVENTS> eventReady{};
  std::array<uint8_t, NUM_EVENTS> eventPending{};

  // 这里前端指的是取指令，而后端则是实际进行计算
  uint64_t frontendCycle = 0;
  uint64_t ddrBusFree = 0;
  uint64_t serialEnd = 0;
  // 一次从DDR取8条指令到I-Buffer；首条取指付出 DDR 读延迟 40 拍，用来减少DDR取指令延迟
  constexpr uint64_t kIFetchLat = 40;
  constexpr uint64_t kIBufInsns = 8;
  uint64_t ibufRemaining = 0;
  uint64_t fetchNextCycle = 0;

  std::vector<UbWindow> ubWindows;
  ubWindows.reserve(queue_.size());

  auto maxAll = [&]() -> uint64_t {
    uint64_t m = std::max(frontendCycle, ddrBusFree);
    for (int i = 0; i < 4; ++i)
      m = std::max(m, engFree[i]);
    return m;
  };

  for (const Instruction &inst : queue_) {
    // 前端取指建模（256B I-Buffer，每 8 条一次突发取指，隐藏在后端执行后面）
    if (ibufRemaining == 0) {
      uint64_t startFetch = std::max(frontendCycle, fetchNextCycle);
      if (!cfg_.noOverlap)
        startFetch = std::max(startFetch, ddrBusFree);
      uint64_t ready = startFetch + kIFetchLat + kIBufInsns;
      if (cfg_.noOverlap) {
        frontendCycle = ready;
      } else {
        if (ready > frontendCycle)
          perf_.perf_ddr_stall_cycles += (ready - frontendCycle);
        frontendCycle = ready;
      }
      fetchNextCycle = startFetch + kIBufInsns;
      ibufRemaining = kIBufInsns;
    }
    --ibufRemaining;

    // 1. 功能层执行
    cmodel_.exec(inst);
    OpCode op = static_cast<OpCode>(inst.opcode);

    // 2. 控制与同步
    if (op == OpCode::NOP) {
      uint64_t s = cfg_.noOverlap ? serialEnd : frontendCycle;
      frontendCycle = s + 1;
      serialEnd = std::max(serialEnd, frontendCycle);
      log_.push_back({inst, s, s + 1, 1});
      continue;
    }

    if (op == OpCode::SYNC || op == OpCode::HALT) {
      uint64_t barrier = maxAll();
      if (barrier > frontendCycle)
        perf_.perf_sync_stall_cycles += (barrier - frontendCycle);
      frontendCycle = barrier + 1;
      serialEnd = frontendCycle;
      for (int i = 0; i < 4; ++i) {
        engFree[i] = frontendCycle;
        engSlotEnd[i].clear();
        engQueueWait[i] = frontendCycle;
      }
      log_.push_back({inst, barrier, frontendCycle, 1});
      if (op == OpCode::HALT)
        break;
      continue;
    }

    if (op == OpCode::SET_EVENT) {
      int eng = static_cast<int>(inst.event.engine);
      uint32_t ev = inst.event.eventId;
      uint64_t t = cfg_.noOverlap ? serialEnd : engFree[eng];
      eventReady[ev] = t;
      eventPending[ev] = 1u;
      log_.push_back({inst, t, t, 0});
      continue;
    }

    if (op == OpCode::WAIT_EVENT) {
      int eng = static_cast<int>(inst.event.engine);
      uint32_t ev = inst.event.eventId;
      uint64_t cur = cfg_.noOverlap ? serialEnd : engFree[eng];
      uint64_t target = eventPending[ev] ? eventReady[ev] : cur;
      if (target > cur) {
        perf_.perf_sync_stall_cycles += (target - cur);
        if (cfg_.noOverlap)
          serialEnd = target;
        else
          engFree[eng] = target;
      }
      eventPending[ev] = 0u;
      log_.push_back({inst, cur, std::max(cur, target),
                      target > cur ? (target - cur) : 0});
      continue;
    }

    // 3. 后端计算 / 搬运指令
    int eng = engineIndexOf(op);
    if (eng < 0)
      continue;

    // 队深 4 的发射反压
    while (engSlotEnd[eng].size() >= QUEUE_DEPTH) {
      uint64_t popReady = engSlotEnd[eng].front();
      engSlotEnd[eng].pop_front();
      if (popReady > frontendCycle)
        frontendCycle = popReady;
    }

    OpTiming t = estimateOpTiming(inst);
    uint64_t start = cfg_.noOverlap ? std::max(serialEnd, frontendCycle)
                                    : std::max(engFree[eng], frontendCycle);

    // DDR 共享半双工总线排程（DMA_LOAD / DMA_STORE）
    if (eng == 0 && t.ddrBursts > 0) {
      uint64_t busWait = (ddrBusFree > start) ? (ddrBusFree - start) : 0u;
      start = std::max(start, ddrBusFree);
      uint64_t busCycles = ceilDiv(t.ddrBursts, 2u);
      ddrBusFree = start + busCycles;
      perf_.perf_ddr_stall_cycles +=
          busWait + t.ddrLatency + t.ddrInflightStall;
      perf_.perf_dma_bytes_useful += t.dmaBytesUseful;
      perf_.perf_dma_bytes_burst += t.dmaBytesBurst;
    }

    // UB 3 端口固定优先级（DMA > MTE > VU）并发冲突解析
    uint64_t bankStall = 0;
    if (!cfg_.noOverlap && t.touchesUB && t.ubActiveCycles > 0) {
      int prio = (eng == 0) ? 0 : (eng == 1 ? 1 : 2);
      uint64_t wEnd = start + t.ubActiveCycles;
      for (const UbWindow &prev : ubWindows) {
        if (prev.prio >= prio)
          continue;
        uint64_t ov = overlapLen(start, wEnd, prev.start, prev.end);
        if (ov > 0) {
          // 按 32 bank 均匀争用期望估算冲突拍数
          uint64_t extra =
              (ov * std::min<uint32_t>(prev.banksPerCycle, t.ubBanksPerCycle)) /
              UB_NUM_BANKS;
          bankStall += extra;
        }
      }
      ubWindows.push_back({start, wEnd + bankStall, t.ubBanksPerCycle, prio});
      perf_.perf_ub_bank_stall_cycles += bankStall;
    }

    uint64_t dur = t.duration + bankStall;
    uint64_t end = start + dur;
    engFree[eng] = end;
    engSlotEnd[eng].push_back(end);
    ++frontendCycle; // 发射占用 1 拍
    if (cfg_.noOverlap)
      serialEnd = end;

    switch (eng) {
    case 0:
      perf_.perf_dma_busy_cycles += dur;
      break;
    case 1:
      perf_.perf_mte_busy_cycles += dur;
      break;
    case 2:
      perf_.perf_cube_busy_cycles += dur;
      perf_.perf_mac_active_ops += t.macActiveOps;
      perf_.perf_mac_total_slots += t.macTotalSlots;
      break;
    case 3:
      perf_.perf_vec_busy_cycles += dur;
      break;
    }
    log_.push_back({inst, start, end, dur});
  }

  perf_.perf_total_cycles =
      cfg_.noOverlap ? std::max(serialEnd, maxAll()) : maxAll();
  queue_.clear();
}

} // namespace eclipse_runtime
