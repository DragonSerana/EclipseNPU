#include "easm_loader.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace eclipse_runtime;

namespace {

int gFailures = 0;

void fail(const std::string &msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  ++gFailures;
}

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " +     \
           #cond);                                                             \
      return;                                                                  \
    }                                                                          \
  } while (0)

Instruction mustParseOne(const std::string &line) {
  Instruction insn{};
  bool hasInsn = false;
  std::string err;
  if (!parseEasmLine(line, 1, insn, hasInsn, err)) {
    fail("parse failed for '" + line + "': " + err);
    return Instruction{};
  }
  if (!hasInsn) {
    fail("expected instruction for '" + line + "'");
    return Instruction{};
  }
  return insn;
}

void roundTripCheck(const std::string &line) {
  Instruction a = mustParseOne(line);
  std::string text = formatInstruction(a);
  Instruction b{};
  bool hasInsn = false;
  std::string err;
  if (!parseEasmLine(text, 1, b, hasInsn, err) || !hasInsn) {
    fail("round-trip reparse failed for '" + text + "' (from '" + line +
         "'): " + err);
    return;
  }
  if (std::memcmp(&a, &b, sizeof(Instruction)) != 0) {
    fail("round-trip byte mismatch for '" + line + "' -> '" + text + "'");
  }
}

void expectReject(const std::string &line, const std::string &tag) {
  Instruction insn{};
  bool hasInsn = false;
  std::string err;
  if (parseEasmLine(line, 1, insn, hasInsn, err)) {
    fail("expected rejection [" + tag + "] for '" + line + "'");
  }
}

void testAll20Opcodes() {
  struct Case {
    const char *line;
    OpCode expectedOp;
  };
  const Case cases[] = {
      {"NOP", OpCode::NOP},
      {"SYNC", OpCode::SYNC},
      {"SET_EVENT engine=DMA event=0", OpCode::SET_EVENT},
      {"WAIT_EVENT engine=VEC event=7", OpCode::WAIT_EVENT},
      {"HALT", OpCode::HALT},
      {"DMA_LOAD local=0x10000000 ddr=0x80000000 rows=128 rowBytes=32 "
       "srcStride=64 dstStride=32 base=1",
       OpCode::DMA_LOAD},
      {"DMA_STORE local=0x10010000 ddr=0x7d000000 rows=1 rowBytes=4 "
       "srcStride=4 dstStride=4 base=2 dtype=fp32",
       OpCode::DMA_STORE},
      {"MTE_LOAD dst=0x10080000 src=0x10000000 rows=128 cols=16 srcStride=32 "
       "trans=1 base=3",
       OpCode::MTE_LOAD},
      {"FIXPIPE_STORE dst=0x10010000 src=0x100a0000 rows=128 cols=128 "
       "dstStride=256 dstDtype=fp16 bias=0x10020000 biasDtype=fp32 relu=1 "
       "base=4",
       OpCode::FIXPIPE_STORE},
      {"MATMUL dst=0x100a0000 lhs=0x10080000 rhs=0x10090000 M=128 N=128 K=16 "
       "acc=1",
       OpCode::MATMUL},
      {"ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 rhs=0x10010000 rows=16 "
       "cols=128 blk=128 stride=0",
       OpCode::ELEMENTWISE_ADD},
      {"ELEMENTWISE_SUB dst=0x10000000 lhs=0x10000000 rhs=0x10010000 rows=16 "
       "cols=128 blk=1 stride=1 dtype=fp32",
       OpCode::ELEMENTWISE_SUB},
      {"ELEMENTWISE_MUL dst=0x10020000 lhs=0x10010000 imm=-1.0 rows=16 "
       "cols=1024 dtype=fp32",
       OpCode::ELEMENTWISE_MUL},
      {"ELEMENTWISE_DIV dst=0x10020000 lhs=0x10010000 rhs=0x10020000 rows=16 "
       "cols=1024 blk=1024 stride=1024 dtype=fp32",
       OpCode::ELEMENTWISE_DIV},
      {"RELU dst=0x10000000 src=0x10000000 n=256", OpCode::RELU},
      {"EXP dst=0x10020000 src=0x10020000 n=16384 dtype=fp32", OpCode::EXP},
      {"RSQRT dst=0x10000000 src=0x10000000 n=896 dtype=fp32", OpCode::RSQRT},
      {"RCP dst=0x10000000 src=0x10000000 n=128", OpCode::RCP},
      {"REDUCE dst=0x10001000 idx=0x10002000 src=0x10000000 rows=1 cols=151936 "
       "kind=ARGMAX dtype=fp16 dstDtype=fp32",
       OpCode::REDUCE},
      {"CAST dst=0x10010000 src=0x10000000 n=16384 srcDtype=fp16 dstDtype=fp32",
       OpCode::CAST},
  };

  for (const Case &c : cases) {
    Instruction insn = mustParseOne(c.line);
    CHECK(static_cast<OpCode>(insn.opcode) == c.expectedOp);
    roundTripCheck(c.line);
  }
}

void testFieldLevelEncoding() {
  {
    Instruction insn = mustParseOne(
        "DMA_LOAD local=0x10000000 ddr=0x80000000 rows=128 rowBytes=32 "
        "srcStride=64 dstStride=32 base=5 dtype=fp32");
    CHECK(insn.opcode == static_cast<uint32_t>(OpCode::DMA_LOAD));
    CHECK(getSrcDType(insn.flags) == DType::FP32);
    CHECK(getBaseRegId(insn.flags) == 5u);
    CHECK(insn.dma.localAddr == 0x10000000u);
    CHECK(insn.dma.ddrAddr == 0x80000000u);
    CHECK(insn.dma.rows == 128u);
    CHECK(insn.dma.rowBytes == 32u);
    CHECK(insn.dma.srcStride == 64u);
    CHECK(insn.dma.dstStride == 32u);
  }

  {
    Instruction insn = mustParseOne(
        "FIXPIPE_STORE dst=0x10010000 src=0x100A0000 rows=64 cols=128 "
        "dstStride=512 dstDtype=fp32 bias=0x10020000 biasDtype=fp32 relu=1 "
        "base=6");
    CHECK(getSrcDType(insn.flags) == DType::FP32);
    CHECK(getDstDType(insn.flags) == DType::FP32);
    CHECK(getBaseRegId(insn.flags) == 6u);
    CHECK((insn.flags & FIXPIPE_BIAS_EN) != 0u);
    CHECK((insn.flags & FIXPIPE_RELU_EN) != 0u);
    CHECK((insn.flags & FIXPIPE_BIAS_FP32) != 0u);
    CHECK(insn.fixpipe.biasAddr == 0x10020000u);
  }

  {
    Instruction insn = mustParseOne(
        "FIXPIPE_STORE dst=0x10010000 src=0x100A0000 rows=64 cols=128");
    CHECK(getSrcDType(insn.flags) == DType::FP32);
    CHECK(getDstDType(insn.flags) == DType::FP16);
    CHECK((insn.flags &
           (FIXPIPE_BIAS_EN | FIXPIPE_RELU_EN | FIXPIPE_BIAS_FP32)) == 0u);
    CHECK(insn.fixpipe.biasAddr == 0u);
    CHECK(insn.fixpipe.dstStride == 0u);
  }

  {
    Instruction insn = mustParseOne(
        "ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 rhs=0x10010000 "
        "rows=32 cols=896 blk=32 stride=32");
    uint32_t w5 = 0, w6 = 0;
    std::memcpy(&w5, reinterpret_cast<const uint8_t *>(&insn) + 0x14, 4);
    std::memcpy(&w6, reinterpret_cast<const uint8_t *>(&insn) + 0x18, 4);
    CHECK((w5 & 0xFFFFu) == 32u);
    CHECK((w5 >> 16) == 896u);
    CHECK((w6 & 0xFFFFu) == 32u);
    CHECK((w6 >> 16) == 32u);
    CHECK((insn.flags & EWISE_IMM_EN) == 0u);
  }

  {
    Instruction insn = mustParseOne(
        "ELEMENTWISE_MUL dst=0x10000000 lhs=0x10000000 imm=0xbf800000 "
        "rows=16 cols=16 dtype=fp32");
    CHECK((insn.flags & EWISE_IMM_EN) != 0u);
    CHECK(insn.ewise.rhsOrImm == 0xBF800000u);
    CHECK(insn.ewise.rhsBlk == 0u);
    CHECK(insn.ewise.rhsStride == 0u);
  }

  {
    // Exact bit-pattern round-trip for -0.0, subnormal, NaN
    roundTripCheck("ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 "
                   "imm=0x80000000 rows=1 cols=16 dtype=fp32");
    roundTripCheck("ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 "
                   "imm=0x00000001 rows=1 cols=16 dtype=fp32");
    roundTripCheck("ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 "
                   "imm=0x7fc01234 rows=1 cols=16 dtype=fp32");
  }

  {
    Instruction insn =
        mustParseOne("REDUCE dst=0x10001000 src=0x10000000 rows=16 cols=151936 "
                     "kind=SQUARE_SUM dtype=fp16 dstDtype=fp32");
    CHECK(insn.reduce.idxAddr == 0u);
    CHECK(insn.reduce.cols == 151936u);
    CHECK(static_cast<ReduceKind>(insn.reduce.kind) == ReduceKind::SQUARE_SUM);
    CHECK(getSrcDType(insn.flags) == DType::FP16);
    CHECK(getDstDType(insn.flags) == DType::FP32);
  }

  {
    Instruction insn = mustParseOne(
        "MTE_LOAD dst=0x10080000 src=0x10000000 rows=16 cols=64 // inline");
    CHECK(insn.mteLoad.srcStride == 0u);
    CHECK((insn.flags & MTE_TRANSPOSE_16X16) == 0u);

    Instruction insn2 =
        mustParseOne("SET_EVENT engine=CUBE event=3 # trailing hash comment");
    CHECK(insn2.event.engine == static_cast<uint32_t>(EngineId::CUBE));
    CHECK(insn2.event.eventId == 3u);
  }
}

void testSpecExamples() {
  const std::string ex1 = R"(
# Example 1: double-buffered event-synced matmul
DMA_LOAD      local=0x10000000 ddr=0x80000000 rows=128 rowBytes=32  srcStride=64  dstStride=32  base=1
DMA_LOAD      local=0x10001000 ddr=0x80004000 rows=16  rowBytes=256 srcStride=256 dstStride=256
SET_EVENT     engine=DMA event=0

WAIT_EVENT    engine=MTE event=0
MTE_LOAD      dst=0x10080000 src=0x10000000 rows=128 cols=16  srcStride=32
MTE_LOAD      dst=0x10090000 src=0x10001000 rows=16  cols=128 srcStride=256
SET_EVENT     engine=MTE event=1

WAIT_EVENT    engine=CUBE event=1
MATMUL        dst=0x100A0000 lhs=0x10080000 rhs=0x10090000 M=128 N=128 K=16 acc=0
SET_EVENT     engine=CUBE event=2

WAIT_EVENT    engine=MTE event=2
FIXPIPE_STORE dst=0x10010000 src=0x100A0000 rows=128 cols=128 dstStride=256 dstDtype=fp16
SET_EVENT     engine=MTE event=3

WAIT_EVENT    engine=DMA event=3
DMA_STORE     local=0x10010000 ddr=0x80010000 rows=128 rowBytes=256 srcStride=256 dstStride=256
SYNC
HALT
)";

  const std::string ex2 = R"(
// Example 2: compiler-decomposed SILU
CAST            dst=0x10010000 src=0x10000000 n=16384 srcDtype=fp16 dstDtype=fp32
ELEMENTWISE_MUL dst=0x10020000 lhs=0x10010000 imm=-1.0 rows=16 cols=1024 dtype=fp32
EXP             dst=0x10020000 src=0x10020000 n=16384 dtype=fp32
ELEMENTWISE_ADD dst=0x10020000 lhs=0x10020000 imm=1.0  rows=16 cols=1024 dtype=fp32
ELEMENTWISE_DIV dst=0x10020000 lhs=0x10010000 rhs=0x10020000 rows=16 cols=1024 blk=1024 stride=1024 dtype=fp32
CAST            dst=0x10000000 src=0x10020000 n=16384 srcDtype=fp32 dstDtype=fp16
SYNC
HALT
)";

  std::vector<Instruction> p1, p2, r1, r2;
  std::string err;
  CHECK(parseEasmString(ex1, p1, err));
  CHECK(p1.size() == 17);
  CHECK(parseEasmString(formatEasm(p1), r1, err));
  CHECK(r1.size() == p1.size());
  CHECK(std::memcmp(p1.data(), r1.data(), p1.size() * sizeof(Instruction)) ==
        0);

  CHECK(parseEasmString(ex2, p2, err));
  CHECK(p2.size() == 8);
  CHECK(parseEasmString(formatEasm(p2), r2, err));
  CHECK(r2.size() == p2.size());
  CHECK(std::memcmp(p2.data(), r2.data(), p2.size() * sizeof(Instruction)) ==
        0);
}

void testRejections() {
  expectReject("ACT dst=0x10000000 src=0x10000000 n=16 kind=RELU",
               "removed ACT");
  expectReject("SILU dst=0x10000000 src=0x10000000 n=16", "removed SILU");
  expectReject("DMA_LOAD desc=0x40000100 local=0x10000000 ddr=0x80000000 "
               "rows=1 rowBytes=16 srcStride=16 dstStride=16",
               "legacy desc=");
  expectReject("SET_EVENT engine=DMA event=8", "event out of range");
  expectReject("SET_EVENT engine=GPU event=0", "invalid engine");
  expectReject("DMA_LOAD local=0x10000000 ddr=0x80000000 rows=1 rowBytes=16 "
               "srcStride=16 dstStride=16 base=8",
               "base out of range");
  expectReject("MATMUL dst=0x100a0000 lhs=0x10080000 rhs=0x10090000 M=16 "
               "N=16 K=16 base=1",
               "unexpected base on MATMUL");
  expectReject("ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 rhs=0x10010000 "
               "rows=65536 cols=16 blk=16 stride=16",
               "ewise rows overflow u16");
  expectReject("ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 rhs=0x10010000 "
               "imm=1.0 rows=16 cols=16 blk=16 stride=16",
               "rhs and imm both set");
  expectReject("ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 rows=16 cols=16",
               "missing rhs and imm");
  expectReject("ELEMENTWISE_ADD dst=0x10000000 lhs=0x10000000 imm=1.0 "
               "rows=16 cols=16 blk=16",
               "blk with imm");
  expectReject("REDUCE dst=0x10001000 idx=0x10002000 src=0x10000000 rows=1 "
               "cols=16 kind=MAX",
               "idx on non-ARGMAX");
  expectReject("CAST dst=0x10010000 src=0x10000000 n=16 srcDtype=fp16 "
               "dstDtype=fp16",
               "CAST same dtype");
  expectReject("EXP dst=0x10000000 src=0x10000000 n=16 kind=EXP",
               "unexpected kind on EXP");
  expectReject("FIXPIPE_STORE dst=0x10010000 src=0x100a0000 rows=16 cols=16 "
               "biasDtype=fp32",
               "biasDtype without bias");
  expectReject("NOP foo=1", "field on NOP");
  expectReject("MTE_LOAD dst=0x10080000 src=0x10000000 rows=16 cols=16 "
               "dtype=fp32",
               "MTE_LOAD fp32");
  expectReject("MATMUL dst=0x100a0000 lhs=0x10080000 rhs=0x10090000 M=16 "
               "N=16 K=16 dtype=fp32",
               "MATMUL fp32");
}

} // namespace

int main() {
  testAll20Opcodes();
  testFieldLevelEncoding();
  testSpecExamples();
  testRejections();
  if (gFailures != 0) {
    std::fprintf(stderr, "test_easm_loader: %d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("test_easm_loader: ALL PASS\n");
  return 0;
}
