#ifndef ECLIPSE_DDR_MODEL_H
#define ECLIPSE_DDR_MODEL_H

#include "sparse_ddr.h"

#include <array>
#include <cstdint>
#include <deque>
#include <random>

namespace eclipse_tb {

struct DdrConfig {
  uint32_t readLatency = 40;
  uint32_t writeLatency = 20;
  uint32_t maxInflightReads = 16;
  uint32_t maxInflightWrites = 16;
  uint32_t maxBurstsPerCycle = 2; // 32B/拍 = 2 x 16B 突发
  uint32_t pageMissPenalty = 0;   // 可选 4 KiB 翻页惩罚（12 拍）
  bool randomJitter = false;      // 10~80 拍随机延迟抖动
  uint32_t jitterMin = 10;
  uint32_t jitterMax = 80;
  uint32_t seed = 0;
};

struct DdrReadResp {
  uint32_t addr = 0;
  uint64_t tag = 0;
  std::array<uint8_t, 16> data{};
};

struct DdrStats {
  uint64_t readBursts = 0;
  uint64_t writeBursts = 0;
  uint64_t busBusyCycles = 0;
  uint64_t stallInflightCycles = 0;
  uint64_t stallBusDirCycles = 0;
  uint64_t pageMissCount = 0;
};

/// 周期级 DDR 行为模型（半双工 32B/拍、16B 突发、延迟与在飞上限）。
class DdrModel {
public:
  static constexpr uint32_t kBurstBytes = 16u;

  explicit DdrModel(const DdrConfig &cfg = DdrConfig{});

  void reset();

  void loadBytes(uint32_t addr, const void *src, size_t len);
  void storeBytes(uint32_t addr, const void *src, size_t len);
  void readBytes(uint32_t addr, void *dst, size_t len) const;

  /// 提交一个 16B 突发读（addr 按 16B 对齐）。队列满或本拍半双工/带宽满时返回
  /// false。
  bool submitRead(uint32_t addr, uint64_t tag = 0);

  /// 提交一个 16B 突发写（addr 按 16B 对齐）。队列满或本拍半双工/带宽满时返回
  /// false。
  bool submitWrite(uint32_t addr, const uint8_t data[16], uint64_t tag = 0);

  /// 推进 1 个时钟周期：处理到期读/写并释放本拍总线窗口。
  void tick();

  /// 取出一个已到达的读响应（若有）。
  bool pollReadResp(DdrReadResp &out);

  size_t pendingReads() const { return inflightReads_.size(); }
  size_t pendingWrites() const { return inflightWrites_.size(); }
  uint64_t cycle() const { return cycle_; }
  const DdrStats &stats() const { return stats_; }
  eclipse_runtime::SparseDDR &mem() { return mem_; }
  const eclipse_runtime::SparseDDR &mem() const { return mem_; }

private:
  struct PendingRead {
    uint64_t readyCycle;
    uint32_t addr;
    uint64_t tag;
  };
  struct PendingWrite {
    uint64_t readyCycle;
    uint32_t addr;
    uint64_t tag;
    std::array<uint8_t, 16> data;
  };

  uint32_t sampleLatency(bool isRead, uint32_t addr);

  DdrConfig cfg_;
  eclipse_runtime::SparseDDR mem_;
  std::mt19937 rng_;
  uint64_t cycle_ = 0;

  // 当前周期总线使用状态（半双工：dir 0=idle, 1=read, 2=write）
  uint32_t cycleDir_ = 0;
  uint32_t cycleBursts_ = 0;
  uint32_t lastPage_ = 0xFFFFFFFFu;

  std::deque<PendingRead> inflightReads_;
  std::deque<PendingWrite> inflightWrites_;
  std::deque<DdrReadResp> readResps_;
  DdrStats stats_{};
};

} // namespace eclipse_tb

#endif
