#ifndef ECLIPSE_SPARSE_DDR_H
#define ECLIPSE_SPARSE_DDR_H

#include "eclipse_assert.h"
#include "eclipse_isa.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace eclipse_runtime {

/// 按 4 KiB 页稀疏分配的 DDR 存储（覆盖 [DDR_ADDR, DDR_ADDR + DDR_SIZE)）。
/// 未写入的页读取时返回 0 且不分配内存；越界立即断言。
class SparseDDR {
public:
  static constexpr uint32_t kPageSize = 4096u;
  static constexpr uint32_t kPageMask = kPageSize - 1u;

  SparseDDR() = default;

  void clear() { pages_.clear(); }

  size_t allocatedPages() const { return pages_.size(); }

  static bool inRange(uint32_t addr, size_t len) {
    if (addr < DDR_ADDR)
      return false;
    uint64_t end = static_cast<uint64_t>(addr) + static_cast<uint64_t>(len);
    uint64_t limit =
        static_cast<uint64_t>(DDR_ADDR) + static_cast<uint64_t>(DDR_SIZE);
    return end <= limit;
  }

  void readBytes(uint32_t addr, void *dst, size_t len) const {
    if (len == 0)
      return;
    ECLIPSE_ASSERT(inRange(addr, len), "SparseDDR read out of range");
    auto *out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < len) {
      uint32_t cur = addr + static_cast<uint32_t>(done);
      uint32_t pageIdx = (cur - DDR_ADDR) / kPageSize;
      uint32_t pageOff = (cur - DDR_ADDR) & kPageMask;
      size_t chunk =
          std::min(len - done, static_cast<size_t>(kPageSize - pageOff));
      auto it = pages_.find(pageIdx);
      if (it == pages_.end()) {
        std::memset(out + done, 0, chunk);
      } else {
        std::memcpy(out + done, it->second.data() + pageOff, chunk);
      }
      done += chunk;
    }
  }

  void writeBytes(uint32_t addr, const void *src, size_t len) {
    if (len == 0)
      return;
    ECLIPSE_ASSERT(inRange(addr, len), "SparseDDR write out of range");
    const auto *in = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < len) {
      uint32_t cur = addr + static_cast<uint32_t>(done);
      uint32_t pageIdx = (cur - DDR_ADDR) / kPageSize;
      uint32_t pageOff = (cur - DDR_ADDR) & kPageMask;
      size_t chunk =
          std::min(len - done, static_cast<size_t>(kPageSize - pageOff));
      auto &page = pages_[pageIdx];
      std::memcpy(page.data() + pageOff, in + done, chunk);
      done += chunk;
    }
  }

  uint32_t readU32(uint32_t addr) const {
    uint32_t v = 0;
    readBytes(addr, &v, sizeof(v));
    return v;
  }

  void writeU32(uint32_t addr, uint32_t v) { writeBytes(addr, &v, sizeof(v)); }

  void copyFrom(uint32_t dstAddr, const SparseDDR &other, uint32_t srcAddr,
                size_t len) {
    if (len == 0)
      return;
    ECLIPSE_ASSERT(inRange(dstAddr, len) && inRange(srcAddr, len),
                   "SparseDDR copy out of range");
    uint8_t buf[kPageSize];
    size_t done = 0;
    while (done < len) {
      size_t chunk = std::min(len - done, static_cast<size_t>(kPageSize));
      other.readBytes(srcAddr + static_cast<uint32_t>(done), buf, chunk);
      writeBytes(dstAddr + static_cast<uint32_t>(done), buf, chunk);
      done += chunk;
    }
  }

private:
  using Page = std::array<uint8_t, kPageSize>;
  std::unordered_map<uint32_t, Page> pages_;
};

} // namespace eclipse_runtime

#endif
