#pragma once

#include <array>
#include <cstdint>

namespace aster::threats {

using Bits = std::uint64_t;
using PieceMasks = std::array<std::array<Bits, 6>, 2>;
inline constexpr int statuses = 6;
inline constexpr int feature_count = 2 * 5 * 64 * statuses;
inline constexpr int capacity = 32;
using Views = std::array<std::array<std::uint16_t, capacity>, 2>;

template<typename PopSquare>
Views encode(const PieceMasks& pieces, const PieceMasks& attacks, int side,
             const std::array<int, 2>& flip, PopSquare pop_square) {
    std::array<Bits, 2> any{};
    for (int color = 0; color < 2; ++color)
        for (const auto mask : attacks[color]) any[color] |= mask;
    Views result{};
    int index = 0;
    for (int color = 0; color < 2; ++color) {
        const auto& enemy = attacks[color ^ 1];
        const Bits minors = enemy[1] | enemy[2];
        const std::array<Bits, 5> peer = {enemy[0], minors, minors, enemy[3], enemy[4]};
        const std::array<Bits, 5> cheaper = {
            0, enemy[0], enemy[0], enemy[0] | minors, enemy[0] | minors | enemy[3]
        };
        for (int type = 0; type < 5; ++type) {
            Bits threatened = pieces[color][type] & any[color ^ 1];
            while (threatened && index < capacity) {
                const int square = pop_square(threatened);
                const Bits bit = Bits{1} << square;
                const int relation = (cheaper[type] & bit) ? 2 : int((peer[type] & bit) != 0);
                const int status = relation + ((any[color] & bit) ? 3 : 0);
                for (int perspective = 0; perspective < 2; ++perspective) {
                    const int piece = 5 * (color ^ perspective) + type;
                    const int feature = 1 + statuses * (64 * piece + (square ^ flip[perspective])) + status;
                    result[perspective ^ side][index] = std::uint16_t(feature);
                }
                ++index;
            }
        }
    }
    return result;
}

} // namespace aster::threats
