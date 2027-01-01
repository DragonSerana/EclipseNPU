#ifndef CMODEL_H
#define CMODEL_H

#include "dtype.h"
#include "eclipse_isa.h"
#include "sparse_ddr.h"

#include <array>
#include <cstdint>
#include <vector>

namespace eclipse_runtime {

/// 整数向上取整除法：ceil(a / b)
inline uint64_t ceilDiv(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

/// 16×16 分形寻址公式（与 docs/spec/isa.md §5 严格一致）
inline uint32_t fractalAddrL0A(uint32_t base, uint32_t m, uint32_t k,
                               uint32_t K1) {
  uint32_t m1 = m >> 4, m0 = m & 15u;
  uint32_t k1 = k >> 4, k0 = k & 15u;
  return base + 2u * (((m1 * K1 + k1) * 16u + k0) * 16u + m0);
}

inline uint32_t fractalAddrL0B(uint32_t base, uint32_t k, uint32_t n,
                               uint32_t N1) {
  uint32_t k1 = k >> 4, k0 = k & 15u;
  uint32_t n1 = n >> 4, n0 = n & 15u;
  return base + 2u * (((k1 * N1 + n1) * 16u + k0) * 16u + n0);
}

// 通过N1知道大块的数量，进而知道行的stride
inline uint32_t fractalAddrL0C(uint32_t base, uint32_t m, uint32_t n,
                               uint32_t N1) {
  uint32_t m1 = m >> 4, m0 = m & 15u;
  uint32_t n1 = n >> 4, n0 = n & 15u;
  return base + 4u * (((m1 * N1 + n1) * 16u + m0) * 16u + n0);
}

/// EclipseNPU v0.3 纯功能模型（无时序，仅 UB / L0A / L0B / L0C 单通路）。
class CModel {
private:
  SparseDDR ddr_;
  std::vector<uint8_t> ub_;
  std::vector<uint8_t> l0a_;
  std::vector<uint8_t> l0b_;
  std::vector<uint8_t> l0c_;
  std::array<uint32_t, NUM_BASE_REGS> baseRegs_{};
  std::array<uint8_t, NUM_EVENTS> events_{};
  uint32_t vuLutMode_ = 0u;
  uint32_t halted_ = 0u;

public:
  CModel();

  void resetState();
  void setVuLutMode(bool enabled);
  bool vuLutMode() const { return vuLutMode_ != 0u; }

  /// Host 写基址寄存器（base[0] 硬连线恒为 0，写入忽略）
  void setBaseReg(uint32_t id, uint32_t value);
  uint32_t baseReg(uint32_t id) const;

  uint8_t eventState(uint32_t id) const;
  void setEventState(uint32_t id, uint8_t val);
  bool halted() const { return halted_ != 0u; }
  void setHalted(bool h) { halted_ = h ? 1u : 0u; }

  /// 执行一条 32B 定长指令（纯功能语义，不含时序）
  void exec(const Instruction &inst);

  // DDR 稀疏页访问
  SparseDDR &ddr() { return ddr_; }
  const SparseDDR &ddr() const { return ddr_; }
  void readDDR(uint32_t addr, void *dst, size_t len) const;
  void writeDDR(uint32_t addr, const void *src, size_t len);

  // 片上存储字节指针（越界断言）
  uint8_t *ubPtr(uint32_t addr, size_t len = 1);
  const uint8_t *ubPtr(uint32_t addr, size_t len = 1) const;
  uint8_t *l0aPtr(uint32_t addr, size_t len = 1);
  const uint8_t *l0aPtr(uint32_t addr, size_t len = 1) const;
  uint8_t *l0bPtr(uint32_t addr, size_t len = 1);
  const uint8_t *l0bPtr(uint32_t addr, size_t len = 1) const;
  uint8_t *l0cPtr(uint32_t addr, size_t len = 1);
  const uint8_t *l0cPtr(uint32_t addr, size_t len = 1) const;

  // 片上存储范围越界检查（仅校验，不返回指针）
  void checkL0ARange(uint32_t addr, size_t len) const;
  void checkL0BRange(uint32_t addr, size_t len) const;
  void checkL0CRange(uint32_t addr, size_t len) const;

  /// 根据 localAddr 自动分派到 UB / L0A / L0B（供 DMA_LOAD）
  uint8_t *localWritePtr(uint32_t addr, size_t len);

  // 元素读写 helper（UB 内）
  float readUBElem(uint32_t addr, DType dt) const;
  void writeUBElem(uint32_t addr, DType dt, float v);

  // VU 64-entry LUT 近似原语（供 --vu=lut 与单测复用）
  static float expLut(float x);
  static float rsqrtLut(float x);
  static float rcpLut(float x);
};

} // namespace eclipse_runtime

#endif
