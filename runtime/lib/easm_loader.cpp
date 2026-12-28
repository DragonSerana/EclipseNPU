#include "easm_loader.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>

namespace eclipse_runtime {

namespace {

using FieldMap = std::map<std::string, std::string>;

std::string makeErr(uint32_t lineNo, const std::string &msg) {
  if (lineNo == 0)
    return msg;
  return "line " + std::to_string(lineNo) + ": " + msg;
}

std::string stripComment(const std::string &line) {
  size_t cut = line.size();
  size_t hash = line.find('#');
  if (hash != std::string::npos && hash < cut)
    cut = hash;
  size_t slash = line.find("//");
  if (slash != std::string::npos && slash < cut)
    cut = slash;
  std::string s = line.substr(0, cut);
  size_t first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return "";
  size_t last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

bool parseU32(const std::string &s, uint32_t &out) {
  if (s.empty() || s[0] == '-' || s[0] == '+')
    return false;
  errno = 0;
  char *end = nullptr;
  unsigned long long v = std::strtoull(s.c_str(), &end, 0);
  if (errno != 0 || end != s.c_str() + s.size() ||
      v > std::numeric_limits<uint32_t>::max())
    return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool parseU16(const std::string &s, uint16_t &out) {
  uint32_t v = 0;
  if (!parseU32(s, v) || v > std::numeric_limits<uint16_t>::max())
    return false;
  out = static_cast<uint16_t>(v);
  return true;
}

bool parseBit01(const std::string &s, uint32_t &out) {
  uint32_t v = 0;
  if (!parseU32(s, v) || v > 1u)
    return false;
  out = v;
  return true;
}

bool parseF32Bits(const std::string &s, uint32_t &out) {
  if (s.empty())
    return false;
  if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
    return parseU32(s, out);
  errno = 0;
  char *end = nullptr;
  float v = std::strtof(s.c_str(), &end);
  if (errno != 0 || end != s.c_str() + s.size())
    return false;
  std::memcpy(&out, &v, sizeof(out));
  return true;
}

bool parseDType(const std::string &s, DType &out) {
  if (s == "fp16") {
    out = DType::FP16;
    return true;
  }
  if (s == "fp32") {
    out = DType::FP32;
    return true;
  }
  return false;
}

const char *dtypeName(DType dt) {
  switch (dt) {
  case DType::FP16:
    return "fp16";
  case DType::BF16:
    return "bf16";
  case DType::FP32:
    return "fp32";
  case DType::INT8:
    return "int8";
  }
  return "unknown";
}

bool parseEngine(const std::string &s, EngineId &out) {
  if (s == "DMA") {
    out = EngineId::DMA;
    return true;
  }
  if (s == "MTE") {
    out = EngineId::MTE;
    return true;
  }
  if (s == "CUBE") {
    out = EngineId::CUBE;
    return true;
  }
  if (s == "VEC") {
    out = EngineId::VEC;
    return true;
  }
  return false;
}

const char *engineName(uint32_t id) {
  switch (static_cast<EngineId>(id)) {
  case EngineId::DMA:
    return "DMA";
  case EngineId::MTE:
    return "MTE";
  case EngineId::CUBE:
    return "CUBE";
  case EngineId::VEC:
    return "VEC";
  }
  return "UNKNOWN";
}

bool parseReduceKind(const std::string &s, ReduceKind &out) {
  if (s == "MAX") {
    out = ReduceKind::MAX;
    return true;
  }
  if (s == "SUM") {
    out = ReduceKind::SUM;
    return true;
  }
  if (s == "SQUARE_SUM") {
    out = ReduceKind::SQUARE_SUM;
    return true;
  }
  if (s == "ARGMAX") {
    out = ReduceKind::ARGMAX;
    return true;
  }
  return false;
}

const char *reduceKindName(uint32_t kind) {
  switch (static_cast<ReduceKind>(kind)) {
  case ReduceKind::MAX:
    return "MAX";
  case ReduceKind::SUM:
    return "SUM";
  case ReduceKind::SQUARE_SUM:
    return "SQUARE_SUM";
  case ReduceKind::ARGMAX:
    return "ARGMAX";
  }
  return "UNKNOWN";
}

bool checkAllowedKeys(const FieldMap &f, const std::set<std::string> &allowed,
                      const std::string &op, uint32_t lineNo,
                      std::string &err) {
  for (const auto &kv : f) {
    if (allowed.find(kv.first) == allowed.end()) {
      err = makeErr(lineNo,
                    "unexpected field '" + kv.first + "' for opcode " + op);
      return false;
    }
  }
  return true;
}

bool reqU32(const FieldMap &f, const char *key, uint32_t &out,
            const std::string &op, uint32_t lineNo, std::string &err) {
  auto it = f.find(key);
  if (it == f.end()) {
    err = makeErr(lineNo,
                  std::string("missing field '") + key + "' for opcode " + op);
    return false;
  }
  if (!parseU32(it->second, out)) {
    err = makeErr(lineNo, std::string("invalid u32 value '") + it->second +
                              "' for field '" + key + "'");
    return false;
  }
  return true;
}

bool optU32(const FieldMap &f, const char *key, uint32_t defVal, uint32_t &out,
            uint32_t lineNo, std::string &err) {
  auto it = f.find(key);
  if (it == f.end()) {
    out = defVal;
    return true;
  }
  if (!parseU32(it->second, out)) {
    err = makeErr(lineNo, std::string("invalid u32 value '") + it->second +
                              "' for field '" + key + "'");
    return false;
  }
  return true;
}

bool reqU16(const FieldMap &f, const char *key, uint16_t &out,
            const std::string &op, uint32_t lineNo, std::string &err) {
  auto it = f.find(key);
  if (it == f.end()) {
    err = makeErr(lineNo,
                  std::string("missing field '") + key + "' for opcode " + op);
    return false;
  }
  if (!parseU16(it->second, out)) {
    err = makeErr(lineNo, std::string("invalid u16 value '") + it->second +
                              "' for field '" + key + "'");
    return false;
  }
  return true;
}

bool optBit01(const FieldMap &f, const char *key, uint32_t defVal,
              uint32_t &out, uint32_t lineNo, std::string &err) {
  auto it = f.find(key);
  if (it == f.end()) {
    out = defVal;
    return true;
  }
  if (!parseBit01(it->second, out)) {
    err = makeErr(lineNo, std::string("invalid 0/1 value '") + it->second +
                              "' for field '" + key + "'");
    return false;
  }
  return true;
}

bool optBaseReg(const FieldMap &f, uint32_t &out, uint32_t lineNo,
                std::string &err) {
  if (!optU32(f, "base", 0u, out, lineNo, err))
    return false;
  if (out >= NUM_BASE_REGS) {
    err = makeErr(lineNo, "base register id out of range (want 0..7): " +
                              std::to_string(out));
    return false;
  }
  return true;
}

bool optDType(const FieldMap &f, const char *key, DType defVal, DType &out,
              uint32_t lineNo, std::string &err) {
  auto it = f.find(key);
  if (it == f.end()) {
    out = defVal;
    return true;
  }
  if (!parseDType(it->second, out)) {
    err = makeErr(lineNo, std::string("invalid dtype '") + it->second +
                              "' for field '" + key + "' (want fp16|fp32)");
    return false;
  }
  return true;
}

bool reqDType(const FieldMap &f, const char *key, DType &out,
              const std::string &op, uint32_t lineNo, std::string &err) {
  auto it = f.find(key);
  if (it == f.end()) {
    err = makeErr(lineNo,
                  std::string("missing field '") + key + "' for opcode " + op);
    return false;
  }
  if (!parseDType(it->second, out)) {
    err = makeErr(lineNo, std::string("invalid dtype '") + it->second +
                              "' for field '" + key + "' (want fp16|fp32)");
    return false;
  }
  return true;
}

std::string hex32(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%x", v);
  return buf;
}

std::string hex32Pad(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return buf;
}

std::string formatImmF32(uint32_t bits) {
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  if (std::isfinite(f)) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(f));
    uint32_t roundTrip = 0;
    if (parseF32Bits(buf, roundTrip) && roundTrip == bits)
      return buf;
  }
  return hex32Pad(bits);
}

bool isEwiseOp(const std::string &op, OpCode &out) {
  if (op == "ELEMENTWISE_ADD") {
    out = OpCode::ELEMENTWISE_ADD;
    return true;
  }
  if (op == "ELEMENTWISE_SUB") {
    out = OpCode::ELEMENTWISE_SUB;
    return true;
  }
  if (op == "ELEMENTWISE_MUL") {
    out = OpCode::ELEMENTWISE_MUL;
    return true;
  }
  if (op == "ELEMENTWISE_DIV") {
    out = OpCode::ELEMENTWISE_DIV;
    return true;
  }
  return false;
}

bool isUnaryOp(const std::string &op, OpCode &out) {
  if (op == "RELU") {
    out = OpCode::RELU;
    return true;
  }
  if (op == "EXP") {
    out = OpCode::EXP;
    return true;
  }
  if (op == "RSQRT") {
    out = OpCode::RSQRT;
    return true;
  }
  if (op == "RCP") {
    out = OpCode::RCP;
    return true;
  }
  return false;
}

const char *opcodeName(OpCode op) {
  switch (op) {
  case OpCode::NOP:
    return "NOP";
  case OpCode::SYNC:
    return "SYNC";
  case OpCode::SET_EVENT:
    return "SET_EVENT";
  case OpCode::WAIT_EVENT:
    return "WAIT_EVENT";
  case OpCode::HALT:
    return "HALT";
  case OpCode::DMA_LOAD:
    return "DMA_LOAD";
  case OpCode::DMA_STORE:
    return "DMA_STORE";
  case OpCode::MTE_LOAD:
    return "MTE_LOAD";
  case OpCode::FIXPIPE_STORE:
    return "FIXPIPE_STORE";
  case OpCode::MATMUL:
    return "MATMUL";
  case OpCode::ELEMENTWISE_ADD:
    return "ELEMENTWISE_ADD";
  case OpCode::ELEMENTWISE_SUB:
    return "ELEMENTWISE_SUB";
  case OpCode::ELEMENTWISE_MUL:
    return "ELEMENTWISE_MUL";
  case OpCode::ELEMENTWISE_DIV:
    return "ELEMENTWISE_DIV";
  case OpCode::RELU:
    return "RELU";
  case OpCode::EXP:
    return "EXP";
  case OpCode::RSQRT:
    return "RSQRT";
  case OpCode::RCP:
    return "RCP";
  case OpCode::REDUCE:
    return "REDUCE";
  case OpCode::CAST:
    return "CAST";
  }
  return "UNKNOWN";
}

} // namespace

bool parseEasmLine(const std::string &line, uint32_t lineNo, Instruction &out,
                   bool &hasInsn, std::string &err) {
  out = Instruction{};
  hasInsn = false;
  err.clear();

  std::string s = stripComment(line);
  if (s.empty())
    return true;

  std::string op;
  FieldMap fields;
  size_t pos = 0;
  while (pos < s.size()) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t'))
      ++pos;
    if (pos >= s.size())
      break;
    size_t end = pos;
    while (end < s.size() && s[end] != ' ' && s[end] != '\t')
      ++end;
    std::string tok = s.substr(pos, end - pos);
    pos = end;
    if (op.empty()) {
      op = tok;
      continue;
    }
    size_t eq = tok.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 == tok.size()) {
      err = makeErr(lineNo, "malformed token '" + tok + "' (want key=value)");
      return false;
    }
    std::string key = tok.substr(0, eq);
    std::string val = tok.substr(eq + 1);
    if (fields.find(key) != fields.end()) {
      err = makeErr(lineNo, "duplicate field '" + key + "'");
      return false;
    }
    fields[key] = val;
  }

  hasInsn = true;
  OpCode code = OpCode::NOP;

  if (op == "NOP" || op == "SYNC" || op == "HALT") {
    if (!checkAllowedKeys(fields, {}, op, lineNo, err))
      return false;
    out.opcode = static_cast<uint32_t>(
        op == "NOP" ? OpCode::NOP
                    : (op == "SYNC" ? OpCode::SYNC : OpCode::HALT));
    out.flags = 0u;
    return true;
  }

  if (op == "SET_EVENT" || op == "WAIT_EVENT") {
    if (!checkAllowedKeys(fields, {"engine", "event"}, op, lineNo, err))
      return false;
    auto itEng = fields.find("engine");
    if (itEng == fields.end()) {
      err = makeErr(lineNo, "missing field 'engine' for opcode " + op);
      return false;
    }
    EngineId eng = EngineId::DMA;
    if (!parseEngine(itEng->second, eng)) {
      err = makeErr(lineNo, "invalid engine '" + itEng->second +
                                "' (want DMA|MTE|CUBE|VEC)");
      return false;
    }
    uint32_t ev = 0;
    if (!reqU32(fields, "event", ev, op, lineNo, err))
      return false;
    if (ev >= NUM_EVENTS) {
      err = makeErr(lineNo,
                    "event id out of range (want 0..7): " + std::to_string(ev));
      return false;
    }
    out.opcode = static_cast<uint32_t>(op == "SET_EVENT" ? OpCode::SET_EVENT
                                                         : OpCode::WAIT_EVENT);
    out.flags = 0u;
    out.event.engine = static_cast<uint32_t>(eng);
    out.event.eventId = ev;
    return true;
  }

  if (op == "DMA_LOAD" || op == "DMA_STORE") {
    if (!checkAllowedKeys(fields,
                          {"local", "ddr", "rows", "rowBytes", "srcStride",
                           "dstStride", "base", "dtype"},
                          op, lineNo, err))
      return false;
    uint32_t base = 0;
    DType dt = DType::FP16;
    if (!optBaseReg(fields, base, lineNo, err) ||
        !optDType(fields, "dtype", DType::FP16, dt, lineNo, err) ||
        !reqU32(fields, "local", out.dma.localAddr, op, lineNo, err) ||
        !reqU32(fields, "ddr", out.dma.ddrAddr, op, lineNo, err) ||
        !reqU32(fields, "rows", out.dma.rows, op, lineNo, err) ||
        !reqU32(fields, "rowBytes", out.dma.rowBytes, op, lineNo, err) ||
        !reqU32(fields, "srcStride", out.dma.srcStride, op, lineNo, err) ||
        !reqU32(fields, "dstStride", out.dma.dstStride, op, lineNo, err))
      return false;
    out.opcode = static_cast<uint32_t>(op == "DMA_LOAD" ? OpCode::DMA_LOAD
                                                        : OpCode::DMA_STORE);
    out.flags = packFlags(dt, DType::FP16, base, 0u);
    return true;
  }

  if (op == "MTE_LOAD") {
    if (!checkAllowedKeys(fields,
                          {"dst", "src", "rows", "cols", "srcStride", "trans",
                           "base", "dtype"},
                          op, lineNo, err))
      return false;
    uint32_t base = 0;
    uint32_t trans = 0;
    DType dt = DType::FP16;
    if (!optBaseReg(fields, base, lineNo, err) ||
        !optBit01(fields, "trans", 0u, trans, lineNo, err) ||
        !optDType(fields, "dtype", DType::FP16, dt, lineNo, err) ||
        !reqU32(fields, "dst", out.mteLoad.dstAddr, op, lineNo, err) ||
        !reqU32(fields, "src", out.mteLoad.srcAddr, op, lineNo, err) ||
        !reqU32(fields, "rows", out.mteLoad.rows, op, lineNo, err) ||
        !reqU32(fields, "cols", out.mteLoad.cols, op, lineNo, err) ||
        !optU32(fields, "srcStride", 0u, out.mteLoad.srcStride, lineNo, err))
      return false;
    if (dt != DType::FP16) {
      err = makeErr(lineNo, "MTE_LOAD currently only supports dtype=fp16");
      return false;
    }
    out.opcode = static_cast<uint32_t>(OpCode::MTE_LOAD);
    out.flags =
        packFlags(dt, DType::FP16, base, trans ? MTE_TRANSPOSE_16X16 : 0u);
    return true;
  }

  if (op == "FIXPIPE_STORE") {
    if (!checkAllowedKeys(fields,
                          {"dst", "src", "rows", "cols", "dstStride",
                           "dstDtype", "bias", "biasDtype", "relu", "base"},
                          op, lineNo, err))
      return false;
    uint32_t base = 0;
    uint32_t relu = 0;
    DType dstDt = DType::FP16;
    DType biasDt = DType::FP16;
    bool hasBiasDType = fields.find("biasDtype") != fields.end();
    if (!optBaseReg(fields, base, lineNo, err) ||
        !optBit01(fields, "relu", 0u, relu, lineNo, err) ||
        !optDType(fields, "dstDtype", DType::FP16, dstDt, lineNo, err) ||
        !optDType(fields, "biasDtype", DType::FP16, biasDt, lineNo, err) ||
        !reqU32(fields, "dst", out.fixpipe.dstAddr, op, lineNo, err) ||
        !reqU32(fields, "src", out.fixpipe.srcAddr, op, lineNo, err) ||
        !optU32(fields, "bias", 0u, out.fixpipe.biasAddr, lineNo, err) ||
        !reqU32(fields, "rows", out.fixpipe.rows, op, lineNo, err) ||
        !reqU32(fields, "cols", out.fixpipe.cols, op, lineNo, err) ||
        !optU32(fields, "dstStride", 0u, out.fixpipe.dstStride, lineNo, err))
      return false;
    if (out.fixpipe.biasAddr == 0u && hasBiasDType) {
      err = makeErr(lineNo, "biasDtype requires non-zero bias address");
      return false;
    }
    uint32_t opFlags = 0u;
    if (out.fixpipe.biasAddr != 0u) {
      opFlags |= FIXPIPE_BIAS_EN;
      if (biasDt == DType::FP32)
        opFlags |= FIXPIPE_BIAS_FP32;
    }
    if (relu != 0u)
      opFlags |= FIXPIPE_RELU_EN;
    out.opcode = static_cast<uint32_t>(OpCode::FIXPIPE_STORE);
    out.flags = packFlags(DType::FP32, dstDt, base, opFlags);
    return true;
  }

  if (op == "MATMUL") {
    if (!checkAllowedKeys(fields,
                          {"dst", "lhs", "rhs", "M", "N", "K", "acc", "dtype"},
                          op, lineNo, err))
      return false;
    uint32_t acc = 0;
    DType dt = DType::FP16;
    if (!optBit01(fields, "acc", 0u, acc, lineNo, err) ||
        !optDType(fields, "dtype", DType::FP16, dt, lineNo, err) ||
        !reqU32(fields, "dst", out.matmul.dstAddr, op, lineNo, err) ||
        !reqU32(fields, "lhs", out.matmul.lhsAddr, op, lineNo, err) ||
        !reqU32(fields, "rhs", out.matmul.rhsAddr, op, lineNo, err) ||
        !reqU32(fields, "M", out.matmul.M, op, lineNo, err) ||
        !reqU32(fields, "N", out.matmul.N, op, lineNo, err) ||
        !reqU32(fields, "K", out.matmul.K, op, lineNo, err))
      return false;
    if (dt != DType::FP16) {
      err = makeErr(lineNo, "MATMUL currently only supports dtype=fp16");
      return false;
    }
    out.opcode = static_cast<uint32_t>(OpCode::MATMUL);
    out.flags = packFlags(dt, DType::FP16, 0u, acc ? MM_ACCUMULATE : 0u);
    return true;
  }

  if (isEwiseOp(op, code)) {
    if (!checkAllowedKeys(fields,
                          {"dst", "lhs", "rhs", "imm", "rows", "cols", "blk",
                           "stride", "dtype"},
                          op, lineNo, err))
      return false;
    bool hasRhs = fields.find("rhs") != fields.end();
    bool hasImm = fields.find("imm") != fields.end();
    if (hasRhs == hasImm) {
      err = makeErr(lineNo, op + " requires exactly one of 'rhs' or 'imm'");
      return false;
    }
    DType dt = DType::FP16;
    if (!optDType(fields, "dtype", DType::FP16, dt, lineNo, err) ||
        !reqU32(fields, "dst", out.ewise.dstAddr, op, lineNo, err) ||
        !reqU32(fields, "lhs", out.ewise.lhsAddr, op, lineNo, err) ||
        !reqU16(fields, "rows", out.ewise.rows, op, lineNo, err) ||
        !reqU16(fields, "cols", out.ewise.cols, op, lineNo, err))
      return false;
    uint32_t opFlags = 0u;
    if (hasImm) {
      if (fields.find("blk") != fields.end() ||
          fields.find("stride") != fields.end()) {
        err = makeErr(lineNo, op + " with imm= must not specify blk or stride");
        return false;
      }
      if (!parseF32Bits(fields.at("imm"), out.ewise.rhsOrImm)) {
        err = makeErr(lineNo,
                      "invalid fp32 immediate '" + fields.at("imm") + "'");
        return false;
      }
      out.ewise.rhsBlk = 0;
      out.ewise.rhsStride = 0;
      opFlags |= EWISE_IMM_EN;
    } else {
      if (!reqU32(fields, "rhs", out.ewise.rhsOrImm, op, lineNo, err) ||
          !reqU16(fields, "blk", out.ewise.rhsBlk, op, lineNo, err) ||
          !reqU16(fields, "stride", out.ewise.rhsStride, op, lineNo, err))
        return false;
    }
    out.opcode = static_cast<uint32_t>(code);
    out.flags = packFlags(dt, dt, 0u, opFlags);
    return true;
  }

  if (isUnaryOp(op, code)) {
    if (!checkAllowedKeys(fields, {"dst", "src", "n", "dtype"}, op, lineNo,
                          err))
      return false;
    DType dt = DType::FP16;
    if (!optDType(fields, "dtype", DType::FP16, dt, lineNo, err) ||
        !reqU32(fields, "dst", out.unary.dstAddr, op, lineNo, err) ||
        !reqU32(fields, "src", out.unary.srcAddr, op, lineNo, err) ||
        !reqU32(fields, "n", out.unary.n, op, lineNo, err))
      return false;
    out.opcode = static_cast<uint32_t>(code);
    out.flags = packFlags(dt, dt, 0u, 0u);
    return true;
  }

  if (op == "REDUCE") {
    if (!checkAllowedKeys(
            fields,
            {"dst", "idx", "src", "rows", "cols", "kind", "dtype", "dstDtype"},
            op, lineNo, err))
      return false;
    auto itKind = fields.find("kind");
    if (itKind == fields.end()) {
      err = makeErr(lineNo, "missing field 'kind' for opcode REDUCE");
      return false;
    }
    ReduceKind kind = ReduceKind::MAX;
    if (!parseReduceKind(itKind->second, kind)) {
      err = makeErr(lineNo, "invalid reduce kind '" + itKind->second +
                                "' (want MAX|SUM|SQUARE_SUM|ARGMAX)");
      return false;
    }
    DType srcDt = DType::FP16;
    if (!optDType(fields, "dtype", DType::FP16, srcDt, lineNo, err))
      return false;
    DType dstDt = srcDt;
    if (!optDType(fields, "dstDtype", srcDt, dstDt, lineNo, err) ||
        !reqU32(fields, "dst", out.reduce.dstAddr, op, lineNo, err) ||
        !optU32(fields, "idx", 0u, out.reduce.idxAddr, lineNo, err) ||
        !reqU32(fields, "src", out.reduce.srcAddr, op, lineNo, err) ||
        !reqU32(fields, "rows", out.reduce.rows, op, lineNo, err) ||
        !reqU32(fields, "cols", out.reduce.cols, op, lineNo, err))
      return false;
    if (kind != ReduceKind::ARGMAX && out.reduce.idxAddr != 0u) {
      err = makeErr(lineNo, "idx must be 0 when REDUCE kind is not ARGMAX");
      return false;
    }
    out.reduce.kind = static_cast<uint32_t>(kind);
    out.opcode = static_cast<uint32_t>(OpCode::REDUCE);
    out.flags = packFlags(srcDt, dstDt, 0u, 0u);
    return true;
  }

  if (op == "CAST") {
    if (!checkAllowedKeys(fields, {"dst", "src", "n", "srcDtype", "dstDtype"},
                          op, lineNo, err))
      return false;
    DType srcDt = DType::FP16;
    DType dstDt = DType::FP32;
    if (!reqDType(fields, "srcDtype", srcDt, op, lineNo, err) ||
        !reqDType(fields, "dstDtype", dstDt, op, lineNo, err) ||
        !reqU32(fields, "dst", out.unary.dstAddr, op, lineNo, err) ||
        !reqU32(fields, "src", out.unary.srcAddr, op, lineNo, err) ||
        !reqU32(fields, "n", out.unary.n, op, lineNo, err))
      return false;
    if (srcDt == dstDt) {
      err = makeErr(lineNo, "CAST srcDtype and dstDtype must differ");
      return false;
    }
    out.opcode = static_cast<uint32_t>(OpCode::CAST);
    out.flags = packFlags(srcDt, dstDt, 0u, 0u);
    return true;
  }

  err = makeErr(lineNo, "unknown opcode '" + op + "'");
  return false;
}

bool parseEasmString(const std::string &text, std::vector<Instruction> &out,
                     std::string &err) {
  out.clear();
  err.clear();
  std::istringstream iss(text);
  std::string line;
  uint32_t lineNo = 0;
  while (std::getline(iss, line)) {
    ++lineNo;
    Instruction insn{};
    bool hasInsn = false;
    if (!parseEasmLine(line, lineNo, insn, hasInsn, err))
      return false;
    if (hasInsn)
      out.push_back(insn);
  }
  return true;
}

bool loadEasmFile(const std::string &path, std::vector<Instruction> &out,
                  std::string &err) {
  std::ifstream ifs(path);
  if (!ifs) {
    err = "cannot open '" + path + "'";
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parseEasmString(oss.str(), out, err);
}

std::string formatInstruction(const Instruction &insn) {
  OpCode op = static_cast<OpCode>(insn.opcode);
  DType srcDt = getSrcDType(insn.flags);
  DType dstDt = getDstDType(insn.flags);
  uint32_t base = getBaseRegId(insn.flags);
  std::ostringstream os;
  os << opcodeName(op);

  switch (op) {
  case OpCode::NOP:
  case OpCode::SYNC:
  case OpCode::HALT:
    break;
  case OpCode::SET_EVENT:
  case OpCode::WAIT_EVENT:
    os << " engine=" << engineName(insn.event.engine)
       << " event=" << insn.event.eventId;
    break;
  case OpCode::DMA_LOAD:
  case OpCode::DMA_STORE:
    os << " local=" << hex32(insn.dma.localAddr)
       << " ddr=" << hex32(insn.dma.ddrAddr) << " rows=" << insn.dma.rows
       << " rowBytes=" << insn.dma.rowBytes
       << " srcStride=" << insn.dma.srcStride
       << " dstStride=" << insn.dma.dstStride;
    if (base != 0u)
      os << " base=" << base;
    if (srcDt != DType::FP16)
      os << " dtype=" << dtypeName(srcDt);
    break;
  case OpCode::MTE_LOAD:
    os << " dst=" << hex32(insn.mteLoad.dstAddr)
       << " src=" << hex32(insn.mteLoad.srcAddr)
       << " rows=" << insn.mteLoad.rows << " cols=" << insn.mteLoad.cols
       << " srcStride=" << insn.mteLoad.srcStride;
    if (insn.flags & MTE_TRANSPOSE_16X16)
      os << " trans=1";
    if (base != 0u)
      os << " base=" << base;
    if (srcDt != DType::FP16)
      os << " dtype=" << dtypeName(srcDt);
    break;
  case OpCode::FIXPIPE_STORE:
    os << " dst=" << hex32(insn.fixpipe.dstAddr)
       << " src=" << hex32(insn.fixpipe.srcAddr)
       << " rows=" << insn.fixpipe.rows << " cols=" << insn.fixpipe.cols
       << " dstStride=" << insn.fixpipe.dstStride
       << " dstDtype=" << dtypeName(dstDt);
    if (insn.flags & FIXPIPE_BIAS_EN) {
      os << " bias=" << hex32(insn.fixpipe.biasAddr) << " biasDtype="
         << ((insn.flags & FIXPIPE_BIAS_FP32) ? "fp32" : "fp16");
    }
    if (insn.flags & FIXPIPE_RELU_EN)
      os << " relu=1";
    if (base != 0u)
      os << " base=" << base;
    break;
  case OpCode::MATMUL:
    os << " dst=" << hex32(insn.matmul.dstAddr)
       << " lhs=" << hex32(insn.matmul.lhsAddr)
       << " rhs=" << hex32(insn.matmul.rhsAddr) << " M=" << insn.matmul.M
       << " N=" << insn.matmul.N << " K=" << insn.matmul.K
       << " acc=" << ((insn.flags & MM_ACCUMULATE) ? 1 : 0);
    if (srcDt != DType::FP16)
      os << " dtype=" << dtypeName(srcDt);
    break;
  case OpCode::ELEMENTWISE_ADD:
  case OpCode::ELEMENTWISE_SUB:
  case OpCode::ELEMENTWISE_MUL:
  case OpCode::ELEMENTWISE_DIV:
    os << " dst=" << hex32(insn.ewise.dstAddr)
       << " lhs=" << hex32(insn.ewise.lhsAddr);
    if (insn.flags & EWISE_IMM_EN) {
      os << " imm=" << formatImmF32(insn.ewise.rhsOrImm)
         << " rows=" << insn.ewise.rows << " cols=" << insn.ewise.cols;
    } else {
      os << " rhs=" << hex32(insn.ewise.rhsOrImm) << " rows=" << insn.ewise.rows
         << " cols=" << insn.ewise.cols << " blk=" << insn.ewise.rhsBlk
         << " stride=" << insn.ewise.rhsStride;
    }
    if (srcDt != DType::FP16)
      os << " dtype=" << dtypeName(srcDt);
    break;
  case OpCode::RELU:
  case OpCode::EXP:
  case OpCode::RSQRT:
  case OpCode::RCP:
    os << " dst=" << hex32(insn.unary.dstAddr)
       << " src=" << hex32(insn.unary.srcAddr) << " n=" << insn.unary.n;
    if (srcDt != DType::FP16)
      os << " dtype=" << dtypeName(srcDt);
    break;
  case OpCode::REDUCE:
    os << " dst=" << hex32(insn.reduce.dstAddr);
    if (static_cast<ReduceKind>(insn.reduce.kind) == ReduceKind::ARGMAX)
      os << " idx=" << hex32(insn.reduce.idxAddr);
    os << " src=" << hex32(insn.reduce.srcAddr) << " rows=" << insn.reduce.rows
       << " cols=" << insn.reduce.cols
       << " kind=" << reduceKindName(insn.reduce.kind);
    if (srcDt != DType::FP16)
      os << " dtype=" << dtypeName(srcDt);
    if (dstDt != srcDt)
      os << " dstDtype=" << dtypeName(dstDt);
    break;
  case OpCode::CAST:
    os << " dst=" << hex32(insn.unary.dstAddr)
       << " src=" << hex32(insn.unary.srcAddr) << " n=" << insn.unary.n
       << " srcDtype=" << dtypeName(srcDt) << " dstDtype=" << dtypeName(dstDt);
    break;
  }
  return os.str();
}

std::string formatEasm(const std::vector<Instruction> &insns) {
  std::ostringstream os;
  for (const Instruction &insn : insns)
    os << formatInstruction(insn) << '\n';
  return os.str();
}

} // namespace eclipse_runtime
