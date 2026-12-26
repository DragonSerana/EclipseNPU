// eclipse-run: 读取 .easm，驱动 Simulator 对拍。
// 用法: eclipse-run <input.easm> <out.raw> [in.raw ...]

#include "simulator.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace eclipse_runtime;

namespace {

uint32_t hexVal(const std::string &s) {
  return static_cast<uint32_t>(std::strtoul(s.c_str(), nullptr, 0));
}

long intVal(const std::string &s) { return std::strtol(s.c_str(), nullptr, 0); }

/// 四条 elementwise 指令共用 EwiseParam，只有 opcode 不同。
OpCode ewiseOpCode(const std::string &name) {
  if (name == "ELEMENTWISE_SUB")
    return OpCode::ELEMENTWISE_SUB;
  if (name == "ELEMENTWISE_MUL")
    return OpCode::ELEMENTWISE_MUL;
  if (name == "ELEMENTWISE_DIV")
    return OpCode::ELEMENTWISE_DIV;
  return OpCode::ELEMENTWISE_ADD;
}

struct Insn {
  std::string op;
  std::map<std::string, std::string> fields;
};

std::vector<Insn> parseEasm(const char *path) {
  std::vector<Insn> insns;
  FILE *fp = std::fopen(path, "r");
  if (!fp) {
    std::fprintf(stderr, "eclipse-run: cannot open '%s'\n", path);
    std::exit(1);
  }
  char line[4096];
  while (std::fgets(line, sizeof(line), fp)) {
    std::string s(line);
    s.erase(s.find_last_not_of(" \t\r\n") + 1);
    if (s.empty() || s[0] == '#')
      continue;
    Insn insn;
    size_t pos = 0;
    while (pos < s.size()) {
      while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t'))
        ++pos;
      size_t end = pos;
      while (end < s.size() && s[end] != ' ' && s[end] != '\t')
        ++end;
      std::string tok = s.substr(pos, end - pos);
      pos = end;
      if (tok.empty())
        continue;
      if (insn.op.empty()) {
        insn.op = tok;
      } else {
        size_t eq = tok.find('=');
        if (eq != std::string::npos)
          insn.fields[tok.substr(0, eq)] = tok.substr(eq + 1);
      }
    }
    insns.push_back(insn);
  }
  std::fclose(fp);
  return insns;
}

} // namespace

/// 一条 DMA_STORE 的 DDR 地址与字节数；多输出的算子（如 argmax 的值+索引）
/// 用它精确指定要 dump 哪几块，而不必依赖“最后一条 store”。
struct DumpSpec {
  uint32_t ddr;
  uint32_t bytes;
  std::string path;
};

bool parseDumpSpec(const std::string &s, DumpSpec &spec) {
  size_t c1 = s.find(':');
  size_t c2 = (c1 == std::string::npos) ? c1 : s.find(':', c1 + 1);
  if (c1 == std::string::npos || c2 == std::string::npos)
    return false;
  spec.ddr = static_cast<uint32_t>(
      std::strtoul(s.substr(0, c1).c_str(), nullptr, 0));
  spec.bytes = static_cast<uint32_t>(
      std::strtoul(s.substr(c1 + 1, c2 - c1 - 1).c_str(), nullptr, 0));
  spec.path = s.substr(c2 + 1);
  return !spec.path.empty();
}

struct LoadSpec {
  uint32_t ddr;
  std::string path;
};

bool parseLoadSpec(const std::string &s, LoadSpec &spec) {
  size_t c1 = s.find(':');
  if (c1 == std::string::npos)
    return false;
  spec.ddr = static_cast<uint32_t>(
      std::strtoul(s.substr(0, c1).c_str(), nullptr, 0));
  spec.path = s.substr(c1 + 1);
  return !spec.path.empty();
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: eclipse-run <input.easm> <out.raw> [in.raw ...] "
                 "[--load <ddr>:<path> ...] [--dump <ddr>:<bytes>:<path> ...]\n");
    return 2;
  }
  const char *easmPath = argv[1];
  const char *outPath = argv[2];

  std::vector<std::string> inputs;
  std::vector<LoadSpec> loads;
  std::vector<DumpSpec> dumps;
  for (int i = 3; i < argc; ++i) {
    if (std::strcmp(argv[i], "--load") == 0) {
      if (i + 1 >= argc || !parseLoadSpec(argv[++i], loads.emplace_back())) {
        std::fprintf(stderr, "eclipse-run: bad --load, want <ddr>:<path>\n");
        return 2;
      }
      continue;
    }
    if (std::strcmp(argv[i], "--dump") == 0) {
      if (i + 1 >= argc || !parseDumpSpec(argv[++i], dumps.emplace_back())) {
        std::fprintf(stderr,
                     "eclipse-run: bad --dump, want <ddr>:<bytes>:<path>\n");
        return 2;
      }
      continue;
    }
    inputs.emplace_back(argv[i]);
  }

  std::vector<Insn> insns = parseEasm(easmPath);
  Simulator sim;

  for (const LoadSpec &spec : loads) {
    FILE *fp = std::fopen(spec.path.c_str(), "rb");
    if (!fp) {
      std::fprintf(stderr, "eclipse-run: cannot open '%s'\n",
                   spec.path.c_str());
      return 2;
    }
    std::fseek(fp, 0, SEEK_END);
    long size = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<uint8_t> buf(size);
    if (size > 0)
      std::fread(buf.data(), 1, size, fp);
    std::fclose(fp);
    sim.writeDDR(spec.ddr, buf.data(), buf.size());
  }

  // 与 EclipseAllocate 一致：顺序输入从 DDR_ACT_BASE 起按 4KB 对齐放置。
  uint32_t inputAddr = DDR_ACT_BASE;
  for (size_t i = 0; i < inputs.size(); ++i) {
    FILE *fp = std::fopen(inputs[i].c_str(), "rb");
    if (!fp) {
      std::fprintf(stderr, "eclipse-run: cannot open '%s'\n",
                   inputs[i].c_str());
      return 2;
    }
    std::fseek(fp, 0, SEEK_END);
    long size = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<uint8_t> buf(size);
    std::fread(buf.data(), 1, size, fp);
    std::fclose(fp);
    sim.writeDDR(inputAddr, buf.data(), buf.size());
    inputAddr += alignUpDDR(static_cast<uint64_t>(buf.size()));
  }

  uint32_t outDdr = 0;
  uint32_t outBytes = 0;

  for (const Insn &insn : insns) {
    const auto &f = insn.fields;
    if (insn.op == "SYNC") {
      sim.push(Instruction{OpCode::SYNC, 0});
      continue;
    }
    const uint32_t descAddr = hexVal(f.at("desc"));
    if (descAddr < DDR_CMD_BASE ||
        descAddr + 64 > DDR_CMD_BASE + DDR_CMD_SIZE) {
      std::fprintf(stderr,
                   "eclipse-run: descriptor 0x%x out of cmd area [0x%x, 0x%x)\n",
                   descAddr, DDR_CMD_BASE, DDR_CMD_BASE + DDR_CMD_SIZE);
      return 2;
    }

    if (insn.op == "DMA_LOAD" || insn.op == "DMA_STORE") {
      DMAParam desc{};
      desc.sramAddr = hexVal(f.at("sram"));
      desc.ddrAddr = hexVal(f.at("ddr"));
      desc.rows = intVal(f.at("rows"));
      desc.cols = intVal(f.at("cols"));
      desc.srcStride = intVal(f.at("srcStride"));
      desc.dstStride = intVal(f.at("dstStride"));
      sim.writeDDR(descAddr, &desc, sizeof(desc));
      sim.push(Instruction{insn.op == "DMA_LOAD" ? OpCode::DMA_LOAD
                                                 : OpCode::DMA_STORE,
                           descAddr});
      if (insn.op == "DMA_STORE") {
        outDdr = desc.ddrAddr;
        outBytes = desc.rows * desc.cols * DTYPE_SIZE;
      }
    } else if (insn.op == "MATMUL") {
      MatmulParam desc{};
      desc.dstAddr = hexVal(f.at("dst"));
      desc.rhsAddr = hexVal(f.at("rhs"));
      desc.lhsAddr = hexVal(f.at("lhs"));
      desc.M = intVal(f.at("M"));
      desc.N = intVal(f.at("N"));
      desc.K = intVal(f.at("K"));
      desc.accumulate = intVal(f.at("acc"));
      desc.transA = intVal(f.at("ta")) != 0;
      desc.transB = intVal(f.at("tb")) != 0;
      sim.writeDDR(descAddr, &desc, sizeof(desc));
      sim.push(Instruction{OpCode::MATMUL, descAddr});
    } else if (insn.op == "ELEMENTWISE_ADD" || insn.op == "ELEMENTWISE_SUB" ||
               insn.op == "ELEMENTWISE_MUL" || insn.op == "ELEMENTWISE_DIV") {
      EwiseParam desc{};
      desc.dstAddr = hexVal(f.at("dst"));
      desc.rhsAddr = hexVal(f.at("rhs"));
      desc.lhsAddr = hexVal(f.at("lhs"));
      desc.rows = intVal(f.at("rows"));
      desc.cols = intVal(f.at("cols"));
      desc.rhsBlk = intVal(f.at("blk"));
      desc.rhsStride = intVal(f.at("stride"));
      sim.writeDDR(descAddr, &desc, sizeof(desc));
      sim.push(Instruction{ewiseOpCode(insn.op), descAddr});
    } else if (insn.op == "ACT") {
      ActParam desc{};
      desc.dstAddr = hexVal(f.at("dst"));
      desc.srcAddr = hexVal(f.at("src"));
      desc.n = intVal(f.at("n"));
      desc.kind = static_cast<ActKind>(intVal(f.at("kind")));
      sim.writeDDR(descAddr, &desc, sizeof(desc));
      sim.push(Instruction{OpCode::ACT, descAddr});
    } else if (insn.op == "REDUCE") {
      ReduceParam desc{};
      desc.dstAddr = hexVal(f.at("dst"));
      desc.srcAddr = hexVal(f.at("src"));
      desc.rows = intVal(f.at("rows"));
      desc.cols = intVal(f.at("cols"));
      desc.kind = static_cast<ReduceKind>(intVal(f.at("kind")));
      if (desc.kind == ReduceKind::ARGMAX)
        desc.idxAddr = hexVal(f.at("idx"));
      sim.writeDDR(descAddr, &desc, sizeof(desc));
      sim.push(Instruction{OpCode::REDUCE, descAddr});
    } else {
      std::fprintf(stderr, "eclipse-run: unknown opcode '%s'\n",
                   insn.op.c_str());
      return 2;
    }
  }

  sim.run();

  std::printf("total cycle = %llu\n",
              static_cast<unsigned long long>(sim.totalCycles()));

  // --dump 显式指定多块输出；没有指定时退回“最后一条 DMA_STORE”。
  if (!dumps.empty()) {
    for (const DumpSpec &spec : dumps) {
      FILE *fp = std::fopen(spec.path.c_str(), "wb");
      if (!fp) {
        std::fprintf(stderr, "eclipse-run: cannot open '%s'\n",
                     spec.path.c_str());
        return 2;
      }
      std::fwrite(sim.cmodel().ddr(spec.ddr), 1, spec.bytes, fp);
      std::fclose(fp);
    }
  } else if (outBytes > 0) {
    FILE *fp = std::fopen(outPath, "wb");
    if (!fp) {
      std::fprintf(stderr, "eclipse-run: cannot open '%s'\n", outPath);
      return 2;
    }
    std::fwrite(sim.cmodel().ddr(outDdr), 1, outBytes, fp);
    std::fclose(fp);
  }
  return 0;
}
