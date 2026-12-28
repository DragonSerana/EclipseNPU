#include "easm_loader.h"
#include "simulator.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace eclipse_runtime;

static constexpr uint32_t A_UB = UB_BASE + 0x0000;
static constexpr uint32_t B_UB = UB_BASE + 0x4000;
static constexpr uint32_t C_UB = UB_BASE + 0x8000;

static constexpr uint32_t A_L0A = L0A_BASE + 0x0000;
static constexpr uint32_t B_L0B = L0B_BASE + 0x0000;
static constexpr uint32_t C_L0C = L0C_BASE + 0x0000;

static constexpr uint32_t A_DDR = DDR_ACT_BASE;
static constexpr uint32_t B_DDR = DDR_ACT_BASE + 0x8000;
static constexpr uint32_t C_DDR = DDR_ACT_BASE + 0x10000;

static Instruction makeSync() {
  Instruction inst{};
  inst.opcode = static_cast<uint32_t>(OpCode::SYNC);
  return inst;
}

static Instruction makeHalt() {
  Instruction inst{};
  inst.opcode = static_cast<uint32_t>(OpCode::HALT);
  return inst;
}

static Instruction makeDma(OpCode op, uint32_t local, uint32_t ddr,
                           uint32_t rows, uint32_t rowBytes, uint32_t srcStride,
                           uint32_t dstStride) {
  Instruction inst{};
  inst.opcode = static_cast<uint32_t>(op);
  inst.flags = packFlags(DType::FP16, DType::FP16, 0u, 0u);
  inst.dma.localAddr = local;
  inst.dma.ddrAddr = ddr;
  inst.dma.rows = rows;
  inst.dma.rowBytes = rowBytes;
  inst.dma.srcStride = srcStride;
  inst.dma.dstStride = dstStride;
  return inst;
}

static Instruction makeMteLoad(uint32_t dst, uint32_t src, uint32_t rows,
                               uint32_t cols, uint32_t srcStride) {
  Instruction inst{};
  inst.opcode = static_cast<uint32_t>(OpCode::MTE_LOAD);
  inst.flags = packFlags(DType::FP16, DType::FP16, 0u, 0u);
  inst.mteLoad.dstAddr = dst;
  inst.mteLoad.srcAddr = src;
  inst.mteLoad.rows = rows;
  inst.mteLoad.cols = cols;
  inst.mteLoad.srcStride = srcStride;
  return inst;
}

static Instruction makeFixpipeStore(uint32_t dst, uint32_t src, uint32_t rows,
                                    uint32_t cols, uint32_t dstStride) {
  Instruction inst{};
  inst.opcode = static_cast<uint32_t>(OpCode::FIXPIPE_STORE);
  inst.flags = packFlags(DType::FP32, DType::FP16, 0u, 0u);
  inst.fixpipe.dstAddr = dst;
  inst.fixpipe.srcAddr = src;
  inst.fixpipe.rows = rows;
  inst.fixpipe.cols = cols;
  inst.fixpipe.dstStride = dstStride;
  return inst;
}

static Instruction makeMatmul(uint32_t dst, uint32_t lhs, uint32_t rhs,
                              uint32_t M, uint32_t N, uint32_t K, bool acc) {
  Instruction inst{};
  inst.opcode = static_cast<uint32_t>(OpCode::MATMUL);
  inst.flags =
      packFlags(DType::FP16, DType::FP16, 0u, acc ? MM_ACCUMULATE : 0u);
  inst.matmul.dstAddr = dst;
  inst.matmul.lhsAddr = lhs;
  inst.matmul.rhsAddr = rhs;
  inst.matmul.M = M;
  inst.matmul.N = N;
  inst.matmul.K = K;
  return inst;
}

static std::vector<uint8_t> readFile(const char *path) {
  FILE *fp = std::fopen(path, "rb");
  if (!fp) {
    std::fprintf(stderr, "failed to open %s\n", path);
    std::exit(1);
  }
  std::fseek(fp, 0, SEEK_END);
  const long size = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (size > 0 && std::fread(data.data(), 1, static_cast<size_t>(size), fp) !=
                      static_cast<size_t>(size)) {
    std::fclose(fp);
    std::exit(1);
  }
  std::fclose(fp);
  return data;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <A.raw> <B.raw> <C.raw> [trace.easm]\n",
                 argv[0]);
    return 1;
  }
  const char *tracePath = (argc >= 5) ? argv[4] : "golden.easm";

  const auto aBytes = readFile(argv[1]);
  const auto bBytes = readFile(argv[2]);

  Simulator sim;
  sim.writeDDR(A_DDR, aBytes.data(), aBytes.size());
  sim.writeDDR(B_DDR, bBytes.data(), bBytes.size());

  std::vector<Instruction> prog;
  constexpr uint32_t tile = 8;
  constexpr uint32_t tk = 128 / tile; // 16
  for (uint32_t i = 0; i < tile; ++i) {
    prog.push_back(makeDma(OpCode::DMA_LOAD, A_UB, A_DDR + i * tk * 2u, 128,
                           tk * 2u, 128 * 2u, tk * 2u));
    prog.push_back(makeDma(OpCode::DMA_LOAD, B_UB, B_DDR + i * tk * 128 * 2u,
                           tk, 128 * 2u, 128 * 2u, 128 * 2u));
    prog.push_back(makeSync());
    prog.push_back(makeMteLoad(A_L0A, A_UB, 128, tk, tk * 2u));
    prog.push_back(makeMteLoad(B_L0B, B_UB, tk, 128, 128 * 2u));
    prog.push_back(makeSync());
    prog.push_back(makeMatmul(C_L0C, A_L0A, B_L0B, 128, 128, tk, i != 0));
    prog.push_back(makeSync());
  }
  prog.push_back(makeFixpipeStore(C_UB, C_L0C, 128, 128, 128 * 2u));
  prog.push_back(makeSync());
  prog.push_back(
      makeDma(OpCode::DMA_STORE, C_UB, C_DDR, 128, 128 * 2u, 256u, 256u));
  prog.push_back(makeSync());
  prog.push_back(makeHalt());

  for (const Instruction &inst : prog)
    sim.push(inst);
  sim.run();

  FILE *tfp = std::fopen(tracePath, "w");
  if (!tfp) {
    std::fprintf(stderr, "failed to open trace file %s\n", tracePath);
    return 1;
  }
  std::string easm = formatEasm(prog);
  std::fwrite(easm.data(), 1, easm.size(), tfp);
  std::fclose(tfp);

  std::vector<uint8_t> cBytes(128 * 128 * 2);
  sim.readDDR(C_DDR, cBytes.data(), cBytes.size());
  FILE *fp = std::fopen(argv[3], "wb");
  std::fwrite(cBytes.data(), 1, cBytes.size(), fp);
  std::fclose(fp);

  std::printf("total cycle = %llu\n",
              static_cast<unsigned long long>(sim.totalCycles()));
  return 0;
}
