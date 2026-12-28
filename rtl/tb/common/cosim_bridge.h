#ifndef ECLIPSE_COSIM_BRIDGE_H
#define ECLIPSE_COSIM_BRIDGE_H

#include "ddr_model.h"
#include "easm_loader.h"
#include "eclipse_isa.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace eclipse_tb {

/// Verilator / CModel 共享对拍桥：加载 v0.3 .easm 到 DDR_CMD_BASE
/// 并比对字节区间。
class CosimBridge {
public:
  explicit CosimBridge(const DdrConfig &cfg = DdrConfig{}) : ddr_(cfg) {}

  bool loadProgram(const std::string &easmPath, uint32_t &insnCount,
                   std::string &err) {
    std::vector<eclipse_runtime::Instruction> insns;
    if (!eclipse_runtime::loadEasmFile(easmPath, insns, err))
      return false;
    const size_t bytes = insns.size() * sizeof(eclipse_runtime::Instruction);
    if (bytes > eclipse_runtime::DDR_CMD_SIZE) {
      err = "program exceeds DDR_CMD_SIZE";
      return false;
    }
    if (!insns.empty())
      ddr_.loadBytes(eclipse_runtime::DDR_CMD_BASE, insns.data(), bytes);
    insnCount = static_cast<uint32_t>(insns.size());
    return true;
  }

  bool compareRegion(uint32_t addr, const void *expected, size_t len,
                     size_t &firstMismatch) const {
    const auto *exp = static_cast<const uint8_t *>(expected);
    std::vector<uint8_t> got(len);
    ddr_.readBytes(addr, got.data(), len);
    for (size_t i = 0; i < len; ++i) {
      if (got[i] != exp[i]) {
        firstMismatch = i;
        return false;
      }
    }
    return true;
  }

  DdrModel &ddr() { return ddr_; }
  const DdrModel &ddr() const { return ddr_; }

private:
  DdrModel ddr_;
};

} // namespace eclipse_tb

#endif
