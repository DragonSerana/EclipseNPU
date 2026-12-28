#ifndef SIMULATOR_H
#define SIMULATOR_H

#include "cmodel.h"
#include "eclipse_isa.h"

#include <array>
#include <cstdint>
#include <vector>

namespace eclipse_runtime {

/// 与 docs/spec/hardware.md §4 同名的性能计数器
struct PerfCounters {
  uint64_t perf_total_cycles = 0;
  uint64_t perf_dma_busy_cycles = 0;
  uint64_t perf_mte_busy_cycles = 0;
  uint64_t perf_cube_busy_cycles = 0;
  uint64_t perf_vec_busy_cycles = 0;
  uint64_t perf_ub_bank_stall_cycles = 0;
  uint64_t perf_ddr_stall_cycles = 0;
  uint64_t perf_sync_stall_cycles = 0;
  uint64_t perf_dma_bytes_useful = 0;
  uint64_t perf_dma_bytes_burst = 0;
  uint64_t perf_mac_active_ops = 0;
  uint64_t perf_mac_total_slots = 0;
};

struct SimConfig {
  uint32_t noOverlap = 0; // 1 = 串行对照（--no-overlap）
  uint32_t sfuLut = 0;    // 1 = 64 项 LUT 近似（--sfu=lut）
};

struct OpTiming {
  uint64_t duration = 0;
  uint64_t ddrBursts = 0;
  uint64_t ddrLatency = 0;
  uint64_t ddrInflightStall = 0;
  uint64_t dmaBytesUseful = 0;
  uint64_t dmaBytesBurst = 0;
  uint64_t macActiveOps = 0;
  uint64_t macTotalSlots = 0;
  uint32_t touchesUB = 0;
  uint32_t ubActiveCycles = 0;
  uint32_t ubBanksPerCycle = 0;
};

struct CycleEntry {
  Instruction inst;
  uint64_t startCycle;
  uint64_t endCycle;
  uint64_t cycles;
};

/// 估算单条指令的资源开销与执行周期（不含跨指令重叠/仲裁）
OpTiming estimateOpTiming(const Instruction &inst);

/// EclipseNPU v0.3 模拟器：功能层 (CModel) + 事件驱动架构时序层。
class Simulator {
private:
  CModel cmodel_;
  SimConfig cfg_{};
  std::vector<Instruction> queue_;
  PerfCounters perf_{};
  std::vector<CycleEntry> log_;

public:
  explicit Simulator(const SimConfig &cfg = SimConfig{});

  void setConfig(const SimConfig &cfg);
  const SimConfig &config() const { return cfg_; }

  void setBaseReg(uint32_t id, uint32_t value);
  uint32_t baseReg(uint32_t id) const;

  void writeDDR(uint32_t addr, const void *buffer, size_t size);
  void readDDR(uint32_t addr, void *buffer, size_t size) const;

  void push(const Instruction &inst);
  void run();

  uint64_t totalCycles() const { return perf_.perf_total_cycles; }
  const PerfCounters &perf() const { return perf_; }
  const std::vector<CycleEntry> &cycleLog() const { return log_; }

  CModel &cmodel() { return cmodel_; }
  const CModel &cmodel() const { return cmodel_; }
};

} // namespace eclipse_runtime

#endif
