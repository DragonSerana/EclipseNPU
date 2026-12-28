#include "easm_loader.h"
#include "simulator.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace eclipse_runtime;

namespace {

int gFailures = 0;

void fail(const char *msg, int line) {
  std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
  ++gFailures;
}

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fail(#cond, __LINE__);                                                   \
      return;                                                                  \
    }                                                                          \
  } while (0)

void testSfuLutContracts() {
  // fp16 normal domain: EXP <= 1 ulp, RSQRT == 0 ulp, RCP <= 1 ulp
  int expMaxUlp = 0, rsqrtMaxUlp = 0, rcpMaxUlp = 0;
  auto orderedKey = [](uint16_t b) -> int64_t {
    return (b & 0x8000u) ? static_cast<int64_t>((~b) & 0xFFFFu)
                         : static_cast<int64_t>(b | 0x8000u);
  };
  for (uint32_t bits = 0; bits <= 0xFFFFu; ++bits) {
    uint16_t h = static_cast<uint16_t>(bits);
    uint16_t exp = (h >> 10) & 0x1Fu;
    if (exp == 0x1Fu)
      continue;
    float x = fp16ToFp32(h);
    double xd = static_cast<double>(x);

    // EXP
    {
      double refd = std::exp(xd);
      uint16_t ref = fp32ToFp16(static_cast<float>(refd));
      uint16_t got = fp32ToFp16(CModel::expLut(x));
      uint16_t re = (ref >> 10) & 0x1Fu;
      if (re >= 1 && re < 0x1Fu) {
        int ulp =
            static_cast<int>(std::llabs(orderedKey(got) - orderedKey(ref)));
        if (ulp > expMaxUlp)
          expMaxUlp = ulp;
      } else if (re == 0x1Fu) {
        CHECK(got == ref);
      }
    }
    // RSQRT (positive finite)
    if (x > 0.0f) {
      double refd = 1.0 / std::sqrt(xd);
      uint16_t ref = fp32ToFp16(static_cast<float>(refd));
      uint16_t got = fp32ToFp16(CModel::rsqrtLut(x));
      uint16_t re = (ref >> 10) & 0x1Fu;
      if (re >= 1 && re < 0x1Fu) {
        int ulp =
            static_cast<int>(std::llabs(orderedKey(got) - orderedKey(ref)));
        if (ulp > rsqrtMaxUlp)
          rsqrtMaxUlp = ulp;
      }
    }
    // RCP (finite non-zero)
    if (x != 0.0f) {
      double refd = 1.0 / xd;
      uint16_t ref = fp32ToFp16(static_cast<float>(refd));
      uint16_t got = fp32ToFp16(CModel::rcpLut(x));
      uint16_t re = (ref >> 10) & 0x1Fu;
      if (re >= 1 && re < 0x1Fu) {
        int ulp =
            static_cast<int>(std::llabs(orderedKey(got) - orderedKey(ref)));
        if (ulp > rcpMaxUlp)
          rcpMaxUlp = ulp;
      }
    }
  }
  CHECK(expMaxUlp <= 1);
  CHECK(rsqrtMaxUlp == 0);
  CHECK(rcpMaxUlp <= 1);

  // Special values
  CHECK(std::isinf(CModel::rcpLut(0.0f)) &&
        !std::signbit(CModel::rcpLut(0.0f)));
  CHECK(std::isinf(CModel::rcpLut(-0.0f)) &&
        std::signbit(CModel::rcpLut(-0.0f)));
  CHECK(CModel::rcpLut(std::numeric_limits<float>::infinity()) == 0.0f);
  CHECK(std::isnan(CModel::rsqrtLut(-1.0f)));
  CHECK(std::isinf(CModel::expLut(90.0f)));
  CHECK(fp32ToFp16(CModel::expLut(20.0f)) == 0x7C00u);
}

void testMatmulFixpipeAndOverlap() {
  const uint32_t M = 32, N = 32, K = 32;
  std::vector<uint16_t> A(M * K), B(K * N), bias(N);
  std::vector<float> ref(M * N, 0.0f);
  for (uint32_t i = 0; i < M * K; ++i)
    A[i] =
        fp32ToFp16(static_cast<float>((static_cast<int>(i % 7) - 3) * 0.25f));
  for (uint32_t i = 0; i < K * N; ++i)
    B[i] = fp32ToFp16(static_cast<float>((static_cast<int>(i % 5) - 2) * 0.5f));
  for (uint32_t j = 0; j < N; ++j)
    bias[j] = fp32ToFp16(0.5f);
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t n = 0; n < N; ++n) {
      float s = 0.0f;
      for (uint32_t k = 0; k < K; ++k)
        s += fp16ToFp32(A[m * K + k]) * fp16ToFp32(B[k * N + n]);
      s += fp16ToFp32(bias[n]);
      ref[m * N + n] = (s > 0.0f) ? s : 0.0f;
    }

  const std::string prog = R"(
    DMA_LOAD local=0x10000000 ddr=0x80000000 rows=32 rowBytes=32 srcStride=64 dstStride=32
    DMA_LOAD local=0x10001000 ddr=0x80001000 rows=16 rowBytes=64 srcStride=64 dstStride=64
    SET_EVENT engine=DMA event=0
    WAIT_EVENT engine=MTE event=0
    MTE_LOAD dst=0x10080000 src=0x10000000 rows=32 cols=16 srcStride=32
    MTE_LOAD dst=0x10090000 src=0x10001000 rows=16 cols=32 srcStride=64
    SET_EVENT engine=MTE event=1
    DMA_LOAD local=0x10002000 ddr=0x80000020 rows=32 rowBytes=32 srcStride=64 dstStride=32
    DMA_LOAD local=0x10003000 ddr=0x80001400 rows=16 rowBytes=64 srcStride=64 dstStride=64
    SET_EVENT engine=DMA event=2
    WAIT_EVENT engine=CUBE event=1
    MATMUL dst=0x100A0000 lhs=0x10080000 rhs=0x10090000 M=32 N=32 K=16 acc=0
    SET_EVENT engine=CUBE event=3
    WAIT_EVENT engine=MTE event=2
    MTE_LOAD dst=0x10084000 src=0x10002000 rows=32 cols=16 srcStride=32
    MTE_LOAD dst=0x10094000 src=0x10003000 rows=16 cols=32 srcStride=64
    SET_EVENT engine=MTE event=4
    WAIT_EVENT engine=CUBE event=4
    MATMUL dst=0x100A0000 lhs=0x10084000 rhs=0x10094000 M=32 N=32 K=16 acc=1
    SET_EVENT engine=CUBE event=5
    DMA_LOAD local=0x10005000 ddr=0x80002000 rows=1 rowBytes=64 srcStride=64 dstStride=64
    SET_EVENT engine=DMA event=6
    WAIT_EVENT engine=MTE event=5
    WAIT_EVENT engine=MTE event=6
    FIXPIPE_STORE dst=0x10006000 src=0x100A0000 rows=32 cols=32 dstStride=128 dstDtype=fp32 bias=0x10005000 biasDtype=fp16 relu=1
    SET_EVENT engine=MTE event=7
    WAIT_EVENT engine=DMA event=7
    DMA_STORE local=0x10006000 ddr=0x80003000 rows=32 rowBytes=128 srcStride=128 dstStride=128
    SYNC
    HALT
  )";

  std::vector<Instruction> insns;
  std::string err;
  CHECK(parseEasmString(prog, insns, err));

  SimConfig ovCfg{};
  ovCfg.noOverlap = 0;
  Simulator simOv(ovCfg);
  simOv.writeDDR(0x80000000, A.data(), A.size() * 2);
  simOv.writeDDR(0x80001000, B.data(), B.size() * 2);
  simOv.writeDDR(0x80002000, bias.data(), bias.size() * 2);
  for (const auto &i : insns)
    simOv.push(i);
  simOv.run();

  std::vector<float> got(M * N, 0.0f);
  simOv.readDDR(0x80003000, got.data(), got.size() * 4);
  for (size_t i = 0; i < got.size(); ++i)
    CHECK(got[i] == ref[i]);

  SimConfig serCfg{};
  serCfg.noOverlap = 1;
  Simulator simSer(serCfg);
  simSer.writeDDR(0x80000000, A.data(), A.size() * 2);
  simSer.writeDDR(0x80001000, B.data(), B.size() * 2);
  simSer.writeDDR(0x80002000, bias.data(), bias.size() * 2);
  for (const auto &i : insns)
    simSer.push(i);
  simSer.run();

  CHECK(simOv.perf().perf_total_cycles < simSer.perf().perf_total_cycles);
  CHECK(simOv.perf().perf_mac_active_ops == 32u * 32u * 32u);
  CHECK(simOv.perf().perf_mac_total_slots == 32u * 32u * 32u);
  CHECK(simOv.perf().perf_dma_bytes_useful > 0);
}

void testBaseRegAndSiluPipeline() {
  const uint32_t N = 16;
  std::vector<uint16_t> x(N), out(N);
  for (uint32_t i = 0; i < N; ++i)
    x[i] = fp32ToFp16(-2.0f + 0.25f * static_cast<float>(i));

  const std::string prog = R"(
    DMA_LOAD local=0x10000000 ddr=0x80000000 rows=1 rowBytes=32 srcStride=32 dstStride=32 base=1
    SYNC
    CAST dst=0x10001000 src=0x10000000 n=16 srcDtype=fp16 dstDtype=fp32
    SYNC
    ELEMENTWISE_MUL dst=0x10002000 lhs=0x10001000 imm=-1.0 rows=1 cols=16 dtype=fp32
    SYNC
    EXP dst=0x10002000 src=0x10002000 n=16 dtype=fp32
    SYNC
    ELEMENTWISE_ADD dst=0x10002000 lhs=0x10002000 imm=1.0 rows=1 cols=16 dtype=fp32
    SYNC
    ELEMENTWISE_DIV dst=0x10002000 lhs=0x10001000 rhs=0x10002000 rows=1 cols=16 blk=16 stride=16 dtype=fp32
    SYNC
    CAST dst=0x10000000 src=0x10002000 n=16 srcDtype=fp32 dstDtype=fp16
    SYNC
    DMA_STORE local=0x10000000 ddr=0x80000000 rows=1 rowBytes=32 srcStride=32 dstStride=32 base=2
    HALT
  )";
  std::vector<Instruction> insns;
  std::string err;
  CHECK(parseEasmString(prog, insns, err));

  SimConfig cfg{};
  cfg.sfuLut = 1;
  Simulator sim(cfg);
  sim.setBaseReg(0, 0x1234); // must remain 0
  CHECK(sim.baseReg(0) == 0u);
  sim.setBaseReg(1, 0x1000);
  sim.setBaseReg(2, 0x2000);
  sim.writeDDR(0x80001000, x.data(), x.size() * 2);
  for (const auto &i : insns)
    sim.push(i);
  sim.run();

  sim.readDDR(0x80002000, out.data(), out.size() * 2);
  for (uint32_t i = 0; i < N; ++i) {
    float xf = fp16ToFp32(x[i]);
    float ref = xf / (1.0f + std::exp(-xf));
    uint16_t refH = fp32ToFp16(ref);
    CHECK(std::abs(static_cast<int>(out[i]) - static_cast<int>(refH)) <= 1);
  }
}

void testReduceArgmaxAndTranspose() {
  std::vector<uint16_t> a = {
      fp32ToFp16(-0.0f),
      fp32ToFp16(0.0f),
      fp32ToFp16(3.0f),
      fp32ToFp16(3.0f),
  };
  a.resize(8, fp32ToFp16(-1.0f));
  Simulator sim;
  sim.writeDDR(0x80000000, a.data(), 16);
  const std::string prog = R"(
    DMA_LOAD local=0x10000000 ddr=0x80000000 rows=1 rowBytes=16 srcStride=16 dstStride=16
    SYNC
    REDUCE dst=0x10001000 idx=0x10002000 src=0x10000000 rows=1 cols=8 kind=ARGMAX dtype=fp16 dstDtype=fp32
    SYNC
    DMA_STORE local=0x10001000 ddr=0x80001000 rows=1 rowBytes=4 srcStride=4 dstStride=4
    DMA_STORE local=0x10002000 ddr=0x80002000 rows=1 rowBytes=4 srcStride=4 dstStride=4
    HALT
  )";
  std::vector<Instruction> insns;
  std::string err;
  CHECK(parseEasmString(prog, insns, err));
  for (const auto &i : insns)
    sim.push(i);
  sim.run();

  float val = 0.0f;
  uint32_t idx = 99;
  sim.readDDR(0x80001000, &val, 4);
  sim.readDDR(0x80002000, &idx, 4);
  CHECK(val == 3.0f);
  CHECK(idx == 2u); // tie picks first index
}

} // namespace

int main() {
  testSfuLutContracts();
  testMatmulFixpipeAndOverlap();
  testBaseRegAndSiluPipeline();
  testReduceArgmaxAndTranspose();
  if (gFailures != 0) {
    std::fprintf(stderr, "test_v03_sim: %d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("test_v03_sim: ALL PASS\n");
  return 0;
}
