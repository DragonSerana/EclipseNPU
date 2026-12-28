#include "ddr_model.h"

#include "eclipse_assert.h"

#include <cstring>

namespace eclipse_tb {

DdrModel::DdrModel(const DdrConfig &cfg) : cfg_(cfg), rng_(cfg.seed) {}

void DdrModel::reset() {
  cycle_ = 0;
  cycleDir_ = 0;
  cycleBursts_ = 0;
  lastPage_ = 0xFFFFFFFFu;
  inflightReads_.clear();
  inflightWrites_.clear();
  readResps_.clear();
  stats_ = DdrStats{};
  rng_.seed(cfg_.seed);
}

void DdrModel::loadBytes(uint32_t addr, const void *src, size_t len) {
  mem_.writeBytes(addr, src, len);
}

void DdrModel::storeBytes(uint32_t addr, const void *src, size_t len) {
  mem_.writeBytes(addr, src, len);
}

void DdrModel::readBytes(uint32_t addr, void *dst, size_t len) const {
  mem_.readBytes(addr, dst, len);
}

uint32_t DdrModel::sampleLatency(bool isRead, uint32_t addr) {
  uint32_t lat = isRead ? cfg_.readLatency : cfg_.writeLatency;
  if (cfg_.randomJitter) {
    std::uniform_int_distribution<uint32_t> dist(cfg_.jitterMin,
                                                 cfg_.jitterMax);
    lat = dist(rng_);
  }
  uint32_t page = (addr - eclipse_runtime::DDR_ADDR) /
                  eclipse_runtime::SparseDDR::kPageSize;
  if (cfg_.pageMissPenalty > 0 && lastPage_ != 0xFFFFFFFFu &&
      lastPage_ != page) {
    lat += cfg_.pageMissPenalty;
    ++stats_.pageMissCount;
  }
  lastPage_ = page;
  return lat;
}

bool DdrModel::submitRead(uint32_t addr, uint64_t tag) {
  ECLIPSE_ASSERT((addr % kBurstBytes) == 0,
                 "DDR read burst must be 16B aligned");
  ECLIPSE_ASSERT(eclipse_runtime::SparseDDR::inRange(addr, kBurstBytes),
                 "DDR read burst out of range");

  if (inflightReads_.size() >= cfg_.maxInflightReads) {
    ++stats_.stallInflightCycles;
    return false;
  }
  if (cycleDir_ == 2u || cycleBursts_ >= cfg_.maxBurstsPerCycle) {
    if (cycleDir_ == 2u)
      ++stats_.stallBusDirCycles;
    return false;
  }

  cycleDir_ = 1u;
  ++cycleBursts_;
  ++stats_.readBursts;
  uint32_t lat = sampleLatency(true, addr);
  inflightReads_.push_back(PendingRead{cycle_ + lat, addr, tag});
  return true;
}

bool DdrModel::submitWrite(uint32_t addr, const uint8_t data[16],
                           uint64_t tag) {
  ECLIPSE_ASSERT((addr % kBurstBytes) == 0,
                 "DDR write burst must be 16B aligned");
  ECLIPSE_ASSERT(eclipse_runtime::SparseDDR::inRange(addr, kBurstBytes),
                 "DDR write burst out of range");

  if (inflightWrites_.size() >= cfg_.maxInflightWrites) {
    ++stats_.stallInflightCycles;
    return false;
  }
  if (cycleDir_ == 1u || cycleBursts_ >= cfg_.maxBurstsPerCycle) {
    if (cycleDir_ == 1u)
      ++stats_.stallBusDirCycles;
    return false;
  }

  cycleDir_ = 2u;
  ++cycleBursts_;
  ++stats_.writeBursts;
  PendingWrite pw{};
  pw.readyCycle = cycle_ + sampleLatency(false, addr);
  pw.addr = addr;
  pw.tag = tag;
  std::memcpy(pw.data.data(), data, kBurstBytes);
  inflightWrites_.push_back(pw);
  return true;
}

void DdrModel::tick() {
  if (cycleBursts_ > 0)
    ++stats_.busBusyCycles;

  ++cycle_;
  cycleDir_ = 0u;
  cycleBursts_ = 0u;

  for (auto it = inflightReads_.begin(); it != inflightReads_.end();) {
    if (it->readyCycle <= cycle_) {
      DdrReadResp resp{};
      resp.addr = it->addr;
      resp.tag = it->tag;
      mem_.readBytes(it->addr, resp.data.data(), kBurstBytes);
      readResps_.push_back(resp);
      it = inflightReads_.erase(it);
    } else {
      ++it;
    }
  }

  for (auto it = inflightWrites_.begin(); it != inflightWrites_.end();) {
    if (it->readyCycle <= cycle_) {
      mem_.writeBytes(it->addr, it->data.data(), kBurstBytes);
      it = inflightWrites_.erase(it);
    } else {
      ++it;
    }
  }
}

bool DdrModel::pollReadResp(DdrReadResp &out) {
  if (readResps_.empty())
    return false;
  out = readResps_.front();
  readResps_.pop_front();
  return true;
}

} // namespace eclipse_tb
