#include "cmodel.h"

#include "eclipse_assert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

using namespace eclipse_runtime;

namespace {

constexpr uint32_t kVuLutEntries = 64u;
constexpr float kLog2E = 1.4426950408889634f;

bool rangeIn(uint32_t addr, size_t len, uint32_t base, uint32_t size) {
  if (addr < base)
    return false;
  uint64_t end = static_cast<uint64_t>(addr) + static_cast<uint64_t>(len);
  uint64_t limit = static_cast<uint64_t>(base) + static_cast<uint64_t>(size);
  return end <= limit;
}

struct VuLutTables {
  float exp2[kVuLutEntries + 1];
  float rsqrt[kVuLutEntries + 1];
  float rcp[kVuLutEntries + 1];

  VuLutTables() {
    for (uint32_t i = 0; i <= kVuLutEntries; ++i) {
      double f = static_cast<double>(i) / static_cast<double>(kVuLutEntries);
      exp2[i] = static_cast<float>(std::exp2(f));
      double mr = 1.0 + 3.0 * f;
      rsqrt[i] = static_cast<float>(1.0 / std::sqrt(mr));
      double md = 1.0 + f;
      rcp[i] = static_cast<float>(1.0 / md);
    }
  }
};

const VuLutTables &vuLutTables() {
  static const VuLutTables tables;
  return tables;
}

} // namespace

CModel::CModel()
    : ub_(UB_SIZE, 0), l0a_(L0A_SIZE, 0), l0b_(L0B_SIZE, 0), l0c_(L0C_SIZE, 0) {
  resetState();
}

void CModel::resetState() {
  std::fill(ub_.begin(), ub_.end(), 0);
  std::fill(l0a_.begin(), l0a_.end(), 0);
  std::fill(l0b_.begin(), l0b_.end(), 0);
  std::fill(l0c_.begin(), l0c_.end(), 0);
  baseRegs_.fill(0u);
  events_.fill(0u);
  halted_ = 0u;
}

void CModel::setVuLutMode(bool enabled) { vuLutMode_ = enabled ? 1u : 0u; }

void CModel::setBaseReg(uint32_t id, uint32_t value) {
  ECLIPSE_ASSERT(id < NUM_BASE_REGS, "baseReg id out of range");
  if (id == 0u)
    return; // base[0] hardwired to 0
  baseRegs_[id] = value;
}

uint32_t CModel::baseReg(uint32_t id) const {
  ECLIPSE_ASSERT(id < NUM_BASE_REGS, "baseReg id out of range");
  return baseRegs_[id];
}

uint8_t CModel::eventState(uint32_t id) const {
  ECLIPSE_ASSERT(id < NUM_EVENTS, "event id out of range");
  return events_[id];
}

void CModel::setEventState(uint32_t id, uint8_t val) {
  ECLIPSE_ASSERT(id < NUM_EVENTS, "event id out of range");
  events_[id] = val;
}

void CModel::readDDR(uint32_t addr, void *dst, size_t len) const {
  ddr_.readBytes(addr, dst, len);
}

void CModel::writeDDR(uint32_t addr, const void *src, size_t len) {
  ddr_.writeBytes(addr, src, len);
}

uint8_t *CModel::ubPtr(uint32_t addr, size_t len) {
  ECLIPSE_ASSERT(rangeIn(addr, len, UB_BASE, UB_SIZE), "UB addr out of range");
  return ub_.data() + (addr - UB_BASE);
}

const uint8_t *CModel::ubPtr(uint32_t addr, size_t len) const {
  ECLIPSE_ASSERT(rangeIn(addr, len, UB_BASE, UB_SIZE), "UB addr out of range");
  return ub_.data() + (addr - UB_BASE);
}

uint8_t *CModel::l0aPtr(uint32_t addr, size_t len) {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0A_BASE, L0A_SIZE),
                 "L0A addr out of range");
  return l0a_.data() + (addr - L0A_BASE);
}

const uint8_t *CModel::l0aPtr(uint32_t addr, size_t len) const {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0A_BASE, L0A_SIZE),
                 "L0A addr out of range");
  return l0a_.data() + (addr - L0A_BASE);
}

uint8_t *CModel::l0bPtr(uint32_t addr, size_t len) {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0B_BASE, L0B_SIZE),
                 "L0B addr out of range");
  return l0b_.data() + (addr - L0B_BASE);
}

const uint8_t *CModel::l0bPtr(uint32_t addr, size_t len) const {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0B_BASE, L0B_SIZE),
                 "L0B addr out of range");
  return l0b_.data() + (addr - L0B_BASE);
}

uint8_t *CModel::l0cPtr(uint32_t addr, size_t len) {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0C_BASE, L0C_SIZE),
                 "L0C addr out of range");
  return l0c_.data() + (addr - L0C_BASE);
}

const uint8_t *CModel::l0cPtr(uint32_t addr, size_t len) const {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0C_BASE, L0C_SIZE),
                 "L0C addr out of range");
  return l0c_.data() + (addr - L0C_BASE);
}

void CModel::checkL0ARange(uint32_t addr, size_t len) const {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0A_BASE, L0A_SIZE),
                 "L0A addr out of range");
}

void CModel::checkL0BRange(uint32_t addr, size_t len) const {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0B_BASE, L0B_SIZE),
                 "L0B addr out of range");
}

void CModel::checkL0CRange(uint32_t addr, size_t len) const {
  ECLIPSE_ASSERT(rangeIn(addr, len, L0C_BASE, L0C_SIZE),
                 "L0C addr out of range");
}

uint8_t *CModel::localWritePtr(uint32_t addr, size_t len) {
  if (rangeIn(addr, len, UB_BASE, UB_SIZE))
    return ubPtr(addr, len);
  if (rangeIn(addr, len, L0A_BASE, L0A_SIZE))
    return l0aPtr(addr, len);
  if (rangeIn(addr, len, L0B_BASE, L0B_SIZE))
    return l0bPtr(addr, len);
  ECLIPSE_ASSERT(false, "DMA_LOAD localAddr must be in UB, L0A, or L0B");
  return nullptr;
}

float CModel::readUBElem(uint32_t addr, DType dt) const {
  if (dt == DType::FP16)
    return fp16ToFp32(loadU16(ubPtr(addr, 2)));
  ECLIPSE_ASSERT(dt == DType::FP32, "readUBElem: only fp16/fp32 supported");
  return loadF32(ubPtr(addr, 4));
}

void CModel::writeUBElem(uint32_t addr, DType dt, float v) {
  if (dt == DType::FP16) {
    storeU16(ubPtr(addr, 2), fp32ToFp16(v));
    return;
  }
  ECLIPSE_ASSERT(dt == DType::FP32, "writeUBElem: only fp16/fp32 supported");
  storeF32(ubPtr(addr, 4), v);
}

float CModel::expLut(float x) {
  if (std::isnan(x))
    return x;
  if (std::isinf(x))
    return std::signbit(x) ? 0.0f : std::numeric_limits<float>::infinity();
  if (x > 88.72284f)
    return std::numeric_limits<float>::infinity();
  if (x < -103.97208f)
    return 0.0f;
  const float t = x * kLog2E;
  const float n = std::floor(t);
  const float f = t - n;
  const float idxF = f * static_cast<float>(kVuLutEntries);
  int i = static_cast<int>(std::floor(idxF));
  if (i < 0)
    i = 0;
  if (i >= static_cast<int>(kVuLutEntries))
    i = static_cast<int>(kVuLutEntries) - 1;
  const float w = idxF - static_cast<float>(i);
  const auto &tbl = vuLutTables().exp2;
  const float y = tbl[i] + w * (tbl[i + 1] - tbl[i]);
  return std::ldexp(y, static_cast<int>(n));
}

float CModel::rsqrtLut(float x) {
  if (std::isnan(x))
    return x;
  if (x == 0.0f)
    return std::signbit(x) ? -std::numeric_limits<float>::infinity()
                           : std::numeric_limits<float>::infinity();
  if (std::signbit(x))
    return std::numeric_limits<float>::quiet_NaN();
  if (std::isinf(x))
    return 0.0f;

  int exp2 = 0;
  float m = std::frexp(x, &exp2); // x = m * 2^exp2, m in [0.5, 1)
  // Adjust to m in [1, 4) with even exponent e
  int e = exp2 - 1;
  m *= 2.0f; // now m in [1, 2)
  if (e & 1) {
    --e;
    m *= 2.0f; // now m in [2, 4), e even
  }
  const float idxF = (m - 1.0f) * (static_cast<float>(kVuLutEntries) / 3.0f);
  int i = static_cast<int>(std::floor(idxF));
  if (i < 0)
    i = 0;
  if (i >= static_cast<int>(kVuLutEntries))
    i = static_cast<int>(kVuLutEntries) - 1;
  const float w = idxF - static_cast<float>(i);
  const auto &tbl = vuLutTables().rsqrt;
  float y = tbl[i] + w * (tbl[i + 1] - tbl[i]);
  y = std::ldexp(y, -e / 2);
  // One Newton-Raphson iteration
  y = y * (1.5f - 0.5f * x * y * y);
  return y;
}

float CModel::rcpLut(float x) {
  if (std::isnan(x))
    return x;
  if (x == 0.0f)
    return std::signbit(x) ? -std::numeric_limits<float>::infinity()
                           : std::numeric_limits<float>::infinity();
  if (std::isinf(x))
    return std::signbit(x) ? -0.0f : 0.0f;

  const bool neg = std::signbit(x);
  const float ax = std::fabs(x);
  int exp2 = 0;
  float m = std::frexp(ax, &exp2); // ax = m * 2^exp2, m in [0.5, 1)
  int e = exp2 - 1;
  m *= 2.0f; // m in [1, 2)
  const float idxF = (m - 1.0f) * static_cast<float>(kVuLutEntries);
  int i = static_cast<int>(std::floor(idxF));
  if (i < 0)
    i = 0;
  if (i >= static_cast<int>(kVuLutEntries))
    i = static_cast<int>(kVuLutEntries) - 1;
  const float w = idxF - static_cast<float>(i);
  const auto &tbl = vuLutTables().rcp;
  float y = tbl[i] + w * (tbl[i + 1] - tbl[i]);
  // One Newton-Raphson iteration in normalized [1, 2) domain to avoid overflow
  y = y * (2.0f - m * y);
  y = std::ldexp(y, -e);
  return neg ? -y : y;
}
