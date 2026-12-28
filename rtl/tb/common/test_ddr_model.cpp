#include "cosim_bridge.h"
#include "ddr_model.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace eclipse_runtime;
using namespace eclipse_tb;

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

void testSparsePageBoundary() {
  SparseDDR mem;
  CHECK(mem.allocatedPages() == 0);
  CHECK(mem.readU32(DDR_ACT_BASE + 0x100) == 0);
  CHECK(mem.allocatedPages() == 0);

  uint8_t pattern[64];
  for (size_t i = 0; i < sizeof(pattern); ++i)
    pattern[i] = static_cast<uint8_t>(i * 3 + 7);
  uint32_t crossAddr = DDR_ACT_BASE + SparseDDR::kPageSize - 16;
  mem.writeBytes(crossAddr, pattern, sizeof(pattern));
  CHECK(mem.allocatedPages() == 2);

  uint8_t readback[64]{};
  mem.readBytes(crossAddr, readback, sizeof(readback));
  CHECK(std::memcmp(pattern, readback, sizeof(pattern)) == 0);
}

void testLatencyAndHalfDuplex() {
  DdrConfig cfg;
  cfg.readLatency = 40;
  cfg.writeLatency = 20;
  DdrModel ddr(cfg);

  uint8_t data[16];
  for (int i = 0; i < 16; ++i)
    data[i] = static_cast<uint8_t>(0xA0 + i);
  ddr.loadBytes(DDR_ACT_BASE, data, 16);

  CHECK(ddr.submitRead(DDR_ACT_BASE, 1));
  CHECK(ddr.submitRead(DDR_ACT_BASE + 16, 2));
  // 半双工：同拍读后写必须被拒
  CHECK(!ddr.submitWrite(DDR_ACT_BASE + 32, data, 3));
  // 带宽上限：每拍最多 2 个 16B 突发
  CHECK(!ddr.submitRead(DDR_ACT_BASE + 32, 4));

  DdrReadResp resp{};
  for (int c = 0; c < 39; ++c) {
    ddr.tick();
    CHECK(!ddr.pollReadResp(resp));
  }
  ddr.tick(); // cycle 40
  CHECK(ddr.pollReadResp(resp));
  CHECK(resp.tag == 1);
  CHECK(std::memcmp(resp.data.data(), data, 16) == 0);
  CHECK(ddr.pollReadResp(resp));
  CHECK(resp.tag == 2);

  CHECK(ddr.submitWrite(DDR_ACT_BASE + 64, data, 10));
  for (int c = 0; c < 19; ++c)
    ddr.tick();
  uint8_t chk[16]{};
  ddr.readBytes(DDR_ACT_BASE + 64, chk, 16);
  CHECK(chk[0] == 0);
  ddr.tick(); // cycle 60 (write latency 20)
  ddr.readBytes(DDR_ACT_BASE + 64, chk, 16);
  CHECK(std::memcmp(chk, data, 16) == 0);
}

void testMaxInflightReads() {
  DdrConfig cfg;
  cfg.readLatency = 40;
  cfg.maxInflightReads = 16;
  DdrModel ddr(cfg);

  int submitted = 0;
  for (int c = 0; c < 10; ++c) {
    for (int b = 0; b < 2; ++b) {
      if (ddr.submitRead(DDR_ACT_BASE + submitted * 16, submitted))
        ++submitted;
    }
    ddr.tick();
  }
  CHECK(submitted == 16);
  CHECK(ddr.pendingReads() == 16);
  CHECK(ddr.stats().stallInflightCycles > 0);
}

void testRandomJitterAndPagePenalty() {
  DdrConfig cfg;
  cfg.randomJitter = true;
  cfg.jitterMin = 10;
  cfg.jitterMax = 80;
  cfg.pageMissPenalty = 12;
  cfg.seed = 42;
  DdrModel ddr(cfg);

  CHECK(ddr.submitRead(DDR_ACT_BASE, 1));
  ddr.tick();
  CHECK(ddr.submitRead(DDR_ACT_BASE + 4096, 2)); // 触发跨页惩罚
  int got = 0;
  DdrReadResp resp{};
  for (int c = 0; c < 120 && got < 2; ++c) {
    ddr.tick();
    while (ddr.pollReadResp(resp))
      ++got;
  }
  CHECK(got == 2);
  CHECK(ddr.stats().pageMissCount == 1);
}

void testCosimBridge() {
  CosimBridge bridge;
  uint8_t exp[32]{};
  for (size_t i = 0; i < sizeof(exp); ++i)
    exp[i] = static_cast<uint8_t>(i + 1);
  bridge.ddr().loadBytes(DDR_WEIGHT_BASE, exp, sizeof(exp));
  size_t mis = 0;
  CHECK(bridge.compareRegion(DDR_WEIGHT_BASE, exp, sizeof(exp), mis));
  exp[17] ^= 0xFF;
  CHECK(!bridge.compareRegion(DDR_WEIGHT_BASE, exp, sizeof(exp), mis));
  CHECK(mis == 17);
}

} // namespace

int main() {
  testSparsePageBoundary();
  testLatencyAndHalfDuplex();
  testMaxInflightReads();
  testRandomJitterAndPagePenalty();
  testCosimBridge();
  if (gFailures != 0) {
    std::fprintf(stderr, "test_ddr_model: %d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("test_ddr_model: ALL PASS\n");
  return 0;
}
