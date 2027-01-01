// eclipse-run: 加载 v0.3 .easm 并驱动事件驱动 Simulator 对拍。
// 用法:
//   eclipse-run <input.easm> <out.raw> [in.raw ...]
//               [--load <ddr>:<path> ...] [--dump <ddr>:<bytes>:<path> ...]
//               [--base <id>=<val> ...] [--no-overlap] [--vu=lut] [--perf]

#include "easm_loader.h"
#include "simulator.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace eclipse_runtime;

namespace {

struct DumpSpec {
  uint32_t ddr = 0;
  uint32_t bytes = 0;
  std::string path;
};

struct LoadSpec {
  uint32_t ddr = 0;
  std::string path;
};

struct BaseSpec {
  uint32_t id = 0;
  uint32_t value = 0;
};

bool parseDumpSpec(const std::string &s, DumpSpec &spec) {
  size_t c1 = s.find(':');
  size_t c2 = (c1 == std::string::npos) ? c1 : s.find(':', c1 + 1);
  if (c1 == std::string::npos || c2 == std::string::npos)
    return false;
  spec.ddr =
      static_cast<uint32_t>(std::strtoul(s.substr(0, c1).c_str(), nullptr, 0));
  spec.bytes = static_cast<uint32_t>(
      std::strtoul(s.substr(c1 + 1, c2 - c1 - 1).c_str(), nullptr, 0));
  spec.path = s.substr(c2 + 1);
  return !spec.path.empty();
}

bool parseLoadSpec(const std::string &s, LoadSpec &spec) {
  size_t c1 = s.find(':');
  if (c1 == std::string::npos)
    return false;
  spec.ddr =
      static_cast<uint32_t>(std::strtoul(s.substr(0, c1).c_str(), nullptr, 0));
  spec.path = s.substr(c1 + 1);
  return !spec.path.empty();
}

bool parseBaseSpec(const std::string &s, BaseSpec &spec) {
  size_t eq = s.find('=');
  if (eq == std::string::npos || eq == 0 || eq + 1 == s.size())
    return false;
  spec.id =
      static_cast<uint32_t>(std::strtoul(s.substr(0, eq).c_str(), nullptr, 0));
  spec.value =
      static_cast<uint32_t>(std::strtoul(s.substr(eq + 1).c_str(), nullptr, 0));
  return spec.id < NUM_BASE_REGS;
}

bool readAllBytes(const std::string &path, std::vector<uint8_t> &buf) {
  FILE *fp = std::fopen(path.c_str(), "rb");
  if (!fp)
    return false;
  std::fseek(fp, 0, SEEK_END);
  long size = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  if (size < 0) {
    std::fclose(fp);
    return false;
  }
  buf.resize(static_cast<size_t>(size));
  if (size > 0 && std::fread(buf.data(), 1, static_cast<size_t>(size), fp) !=
                      static_cast<size_t>(size)) {
    std::fclose(fp);
    return false;
  }
  std::fclose(fp);
  return true;
}

bool writeAllBytes(const std::string &path, const void *data, size_t size) {
  FILE *fp = std::fopen(path.c_str(), "wb");
  if (!fp)
    return false;
  if (size > 0)
    std::fwrite(data, 1, size, fp);
  std::fclose(fp);
  return true;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(
        stderr, "usage: eclipse-run <input.easm> <out.raw> [in.raw ...] "
                "[--load <ddr>:<path> ...] [--dump <ddr>:<bytes>:<path> ...] "
                "[--base <id>=<val> ...] [--no-overlap] [--vu=lut] [--perf]\n");
    return 2;
  }

  const char *easmPath = argv[1];
  const char *outPath = argv[2];

  std::vector<std::string> inputs;
  std::vector<LoadSpec> loads;
  std::vector<DumpSpec> dumps;
  std::vector<BaseSpec> bases;
  SimConfig cfg{};
  bool printPerf = false;

  for (int i = 3; i < argc; ++i) {
    if (std::strcmp(argv[i], "--load") == 0) {
      LoadSpec spec;
      if (i + 1 >= argc || !parseLoadSpec(argv[++i], spec)) {
        std::fprintf(stderr, "eclipse-run: bad --load, want <ddr>:<path>\n");
        return 2;
      }
      loads.push_back(spec);
    } else if (std::strcmp(argv[i], "--dump") == 0) {
      DumpSpec spec;
      if (i + 1 >= argc || !parseDumpSpec(argv[++i], spec)) {
        std::fprintf(stderr,
                     "eclipse-run: bad --dump, want <ddr>:<bytes>:<path>\n");
        return 2;
      }
      dumps.push_back(spec);
    } else if (std::strcmp(argv[i], "--base") == 0) {
      BaseSpec spec;
      if (i + 1 >= argc || !parseBaseSpec(argv[++i], spec)) {
        std::fprintf(stderr, "eclipse-run: bad --base, want <0..7>=<val>\n");
        return 2;
      }
      bases.push_back(spec);
    } else if (std::strcmp(argv[i], "--no-overlap") == 0) {
      cfg.noOverlap = 1u;
    } else if (std::strcmp(argv[i], "--vu=lut") == 0) {
      cfg.vuLut = 1u;
    } else if (std::strcmp(argv[i], "--perf") == 0) {
      printPerf = true;
    } else {
      inputs.emplace_back(argv[i]);
    }
  }

  std::vector<Instruction> insns;
  std::string err;
  if (!loadEasmFile(easmPath, insns, err)) {
    std::fprintf(stderr, "eclipse-run: %s: %s\n", easmPath, err.c_str());
    return 2;
  }

  Simulator sim(cfg);
  for (const BaseSpec &b : bases)
    sim.setBaseReg(b.id, b.value);

  for (const LoadSpec &spec : loads) {
    std::vector<uint8_t> buf;
    if (!readAllBytes(spec.path, buf)) {
      std::fprintf(stderr, "eclipse-run: cannot open '%s'\n",
                   spec.path.c_str());
      return 2;
    }
    sim.writeDDR(spec.ddr, buf.data(), buf.size());
  }

  uint32_t inputAddr = DDR_ACT_BASE;
  for (const std::string &path : inputs) {
    std::vector<uint8_t> buf;
    if (!readAllBytes(path, buf)) {
      std::fprintf(stderr, "eclipse-run: cannot open '%s'\n", path.c_str());
      return 2;
    }
    sim.writeDDR(inputAddr, buf.data(), buf.size());
    inputAddr += alignUpDDR(static_cast<uint64_t>(buf.size()));
  }

  uint32_t outDdr = 0;
  uint32_t outBytes = 0;
  for (const Instruction &insn : insns) {
    sim.push(insn);
    if (static_cast<OpCode>(insn.opcode) == OpCode::DMA_STORE) {
      uint32_t baseId = getBaseRegId(insn.flags);
      outDdr = insn.dma.ddrAddr + sim.baseReg(baseId);
      outBytes = insn.dma.rows * insn.dma.rowBytes;
    }
  }

  // 把指令流本身也写入 DDR_CMD_BASE 供检查/对齐硬件模型
  if (!insns.empty() && insns.size() * sizeof(Instruction) <= DDR_CMD_SIZE) {
    sim.writeDDR(DDR_CMD_BASE, insns.data(),
                 insns.size() * sizeof(Instruction));
  }

  sim.run();

  const PerfCounters &p = sim.perf();
  std::printf("total cycle = %llu\n",
              static_cast<unsigned long long>(p.perf_total_cycles));
  if (printPerf) {
    std::printf("perf_total_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_total_cycles));
    std::printf("perf_dma_busy_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_dma_busy_cycles));
    std::printf("perf_mte_busy_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_mte_busy_cycles));
    std::printf("perf_cube_busy_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_cube_busy_cycles));
    std::printf("perf_vec_busy_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_vec_busy_cycles));
    std::printf("perf_ub_bank_stall_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_ub_bank_stall_cycles));
    std::printf("perf_ddr_stall_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_ddr_stall_cycles));
    std::printf("perf_sync_stall_cycles = %llu\n",
                static_cast<unsigned long long>(p.perf_sync_stall_cycles));
    std::printf("perf_dma_bytes_useful = %llu\n",
                static_cast<unsigned long long>(p.perf_dma_bytes_useful));
    std::printf("perf_dma_bytes_burst = %llu\n",
                static_cast<unsigned long long>(p.perf_dma_bytes_burst));
    std::printf("perf_mac_active_ops = %llu\n",
                static_cast<unsigned long long>(p.perf_mac_active_ops));
    std::printf("perf_mac_total_slots = %llu\n",
                static_cast<unsigned long long>(p.perf_mac_total_slots));
  }

  if (!dumps.empty()) {
    for (const DumpSpec &spec : dumps) {
      std::vector<uint8_t> buf(spec.bytes);
      sim.readDDR(spec.ddr, buf.data(), spec.bytes);
      if (!writeAllBytes(spec.path, buf.data(), spec.bytes)) {
        std::fprintf(stderr, "eclipse-run: cannot open '%s'\n",
                     spec.path.c_str());
        return 2;
      }
    }
  } else if (outBytes > 0) {
    std::vector<uint8_t> buf(outBytes);
    sim.readDDR(outDdr, buf.data(), outBytes);
    if (!writeAllBytes(outPath, buf.data(), outBytes)) {
      std::fprintf(stderr, "eclipse-run: cannot open '%s'\n", outPath);
      return 2;
    }
  }
  return 0;
}
