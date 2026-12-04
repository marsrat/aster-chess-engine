#pragma once

#include "chess.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace aster::nnue {

inline constexpr int king_buckets = 16;
inline constexpr int features = 12 * 64 + 4;

inline int transform_for(const Position& pos, Side side) {
    return (side == BLACK ? 56 : 0) ^ ((pos.king[side] & 4) ? 7 : 0);
}

template<typename Sum, std::size_t Width>
struct alignas(64) CacheEntry {
    using Lane = std::array<std::int16_t, Width>;
    std::array<Sum, Width> sum{};
    uint64_t pieces[13]{};
    int rights = 0;
    bool initialized = false;

    template<bool Add>
    void apply(const Lane& weights) {
        for (std::size_t i = 0; i < sum.size(); ++i)
            sum[i] = Sum(Add ? sum[i] + weights[i] : sum[i] - weights[i]);
    }

    void update(const Position& pos, const Lane& biases, const Lane* rows, int transform, Side side) {
        if (!initialized) {
            std::copy(biases.begin(), biases.end(), sum.begin());
            initialized = true;
        }
        for (int p = WP; p <= BK; ++p) {
            const uint64_t next = pos.bb[p];
            if (pieces[p] == next) continue;
            const Lane* placements = rows + 64 * ((p - WP + 6 * side) % 12);
            uint64_t added = next & ~pieces[p];
            uint64_t removed = pieces[p] & ~next;
            while (removed) apply<false>(placements[pop_lsb(removed) ^ transform]);
            while (added) apply<true>(placements[pop_lsb(added) ^ transform]);
            pieces[p] = next;
        }
        uint64_t changed_rights = uint64_t(rights ^ pos.rights);
        while (changed_rights) {
            const int right = pop_lsb(changed_rights);
            const Lane& weights = rows[768 + (right ^ (2 * side) ^ (transform & 1))];
            if (pos.rights & (1 << right)) apply<true>(weights);
            else apply<false>(weights);
        }
        rights = pos.rights;
    }
};

template<typename Sum = std::int16_t, std::size_t Width>
const std::array<Sum, Width>& accumulator(const Position& pos,
        const std::array<std::int16_t, Width>& biases,
        const std::array<std::int16_t, Width>* weights, Side side) {
    static thread_local CacheEntry<Sum, Width> cache[2][2][king_buckets];
    const int transform = transform_for(pos, side);
    const int king = pos.king[side] ^ transform;
    const int bucket = 4 * std::min(3, king >> 3) + (king & 7);
    auto& entry = cache[side][transform & 1][bucket];
    entry.update(pos, biases, weights + bucket * features, transform, side);
    return entry.sum;
}

} // namespace aster::nnue
