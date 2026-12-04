#pragma once

#include <cstdint>

namespace aster::data {

struct Record32 {
    std::uint64_t occ;
    std::uint8_t pieces[16];
    std::int16_t cp;
    std::uint16_t wdl_q15; // 0..32768 representing expected score [0.0, 1.0]
    std::uint8_t stm;      // 0 = WHITE, 1 = BLACK
    std::uint8_t count;    // 4..32
    std::uint16_t flags;   // source / metadata flags
};

static_assert(sizeof(Record32) == 32);

} // namespace aster::data
