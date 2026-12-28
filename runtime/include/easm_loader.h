#ifndef ECLIPSE_EASM_LOADER_H
#define ECLIPSE_EASM_LOADER_H

#include "eclipse_isa.h"

#include <cstdint>
#include <string>
#include <vector>

namespace eclipse_runtime {

bool parseEasmLine(const std::string &line, uint32_t lineNo, Instruction &out,
                   bool &hasInsn, std::string &err);

bool parseEasmString(const std::string &text, std::vector<Instruction> &out,
                     std::string &err);

bool loadEasmFile(const std::string &path, std::vector<Instruction> &out,
                  std::string &err);

std::string formatInstruction(const Instruction &insn);

std::string formatEasm(const std::vector<Instruction> &insns);

} // namespace eclipse_runtime

#endif
