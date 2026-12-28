#ifndef ECLIPSE_DIALECT_ECLIPSE_CONSTANTS_H
#define ECLIPSE_DIALECT_ECLIPSE_CONSTANTS_H

#include <cstdint>

namespace mlir::eclipse {

constexpr uint32_t UB_MEMORY_SPACE = 0;
constexpr uint32_t DDR_MEMORY_SPACE = 1;
constexpr uint32_t L0A_MEMORY_SPACE = 2;
constexpr uint32_t L0B_MEMORY_SPACE = 3;
constexpr uint32_t L0C_MEMORY_SPACE = 4;

constexpr uint64_t UB_ALIGNMENT = 32;
constexpr uint64_t L0A_ALIGNMENT = 512;
constexpr uint64_t L0B_ALIGNMENT = 512;
constexpr uint64_t L0C_ALIGNMENT = 1024;

} // namespace mlir::eclipse

#endif // ECLIPSE_DIALECT_ECLIPSE_CONSTANTS_H
