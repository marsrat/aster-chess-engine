#include "chess.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace aster {
namespace {

constexpr int accumulator_scale = 256;
constexpr int output_scale = 600;
constexpr int head_scale = 4096;
constexpr int material_value[] = {0, 100, 320, 330, 510, 960, 0};
constexpr int phase_value[] = {0, 0, 1, 1, 2, 4, 0};

#include "neural_weights.inc"

constexpr int hidden = int(sizeof(feature_bias) / sizeof(feature_bias[0]));

struct alignas(64) Perspective {
    std::array<std::int16_t, hidden> accumulator{};
    int bucket = -1;
    int reflection = -1;

    bool prepare(int king, Side side) {
        const int next_reflection = (side == BLACK ? 56 : 0) ^ ((king & 4) ? 7 : 0);
        const int relative_king = king ^ next_reflection;
        const int next_bucket = 4 * ((relative_king >> 3) >= 2) + (relative_king & 7);
        if (next_bucket == bucket && next_reflection == reflection) return false;
        std::copy_n(feature_bias, hidden, accumulator.begin());
        bucket = next_bucket;
        reflection = next_reflection;
        return true;
    }

    template<bool add>
    void adjust(int feature) {
        const auto& lane = feature_weights[bucket][feature];
        for (int h = 0; h < hidden; ++h)
            accumulator[h] = std::int16_t(add ? accumulator[h] + lane[h] : accumulator[h] - lane[h]);
    }

    template<bool add>
    void adjust_pieces(int base, uint64_t squares) {
        while (squares) adjust<add>(base + (pop_lsb(squares) ^ reflection));
    }

    void castling(Side side, int old_rights, int new_rights) {
        int changed = old_rights ^ new_rights;
        while (changed) {
            uint64_t bits = uint64_t(changed);
            const int index = pop_lsb(bits);
            changed = int(bits);
            const int feature = 768 + (index ^ (2 * int(side)) ^ (reflection & 1));
            if (new_rights & (1 << index)) adjust<true>(feature);
            else adjust<false>(feature);
        }
    }
};

struct Cache {
    Perspective views[2];
    uint64_t pieces[13]{};
    int phase = 0;
    int material = 0;
    int rights = 0;

    void update(const Position& pos) {
        const bool fresh[2] = {
            views[WHITE].prepare(pos.king[WHITE], WHITE),
            views[BLACK].prepare(pos.king[BLACK], BLACK),
        };
        for (int p = WP; p <= BK; ++p) {
            const uint64_t next = pos.bb[p], previous = pieces[p];
            const int white_base = (p - 1) * 64;
            const int black_base = (p > WK ? p - 7 : p + 5) * 64;
            if (fresh[WHITE]) views[WHITE].adjust_pieces<true>(white_base, next);
            if (fresh[BLACK]) views[BLACK].adjust_pieces<true>(black_base, next);
            if (next == previous) continue;
            const uint64_t added = next & ~previous, removed = previous & ~next;
            if (!fresh[WHITE]) {
                views[WHITE].adjust_pieces<true>(white_base, added);
                views[WHITE].adjust_pieces<false>(white_base, removed);
            }
            if (!fresh[BLACK]) {
                views[BLACK].adjust_pieces<true>(black_base, added);
                views[BLACK].adjust_pieces<false>(black_base, removed);
            }
            const int change = popcount(added) - popcount(removed);
            const int type = type_of(Piece(p));
            phase += change * phase_value[type];
            material += change * material_value[type] * (p <= WK ? 1 : -1);
            pieces[p] = next;
        }
        views[WHITE].castling(WHITE, fresh[WHITE] ? 0 : rights, pos.rights);
        views[BLACK].castling(BLACK, fresh[BLACK] ? 0 : rights, pos.rights);
        rights = pos.rights;
    }

    int value(Side side, bool include_material) const {
        std::int64_t middle = 0, ending = 0;
        for (int h = 0; h < hidden; ++h) {
            const int white = std::clamp<int>(views[WHITE].accumulator[h], 0, accumulator_scale);
            const int black = std::clamp<int>(views[BLACK].accumulator[h], 0, accumulator_scale);
            const int change = white * white - black * black;
            middle += change * positional_head[0][h];
            ending += change * positional_head[1][h];
        }
        const int phase_weight = std::min(24, phase);
        const std::int64_t mixed = phase_weight * middle + (24 - phase_weight) * ending;
        constexpr std::int64_t divisor = 24LL * accumulator_scale * accumulator_scale * head_scale;
        const int white_score = (include_material ? material : 0) + int(mixed * output_scale / divisor);
        return (side == WHITE ? white_score : -white_score) + neural_tempo;
    }
};

} // namespace

int evaluate_compact(const Position& pos) {
    static thread_local Cache cache;
    cache.update(pos);
    return cache.value(pos.side, false);
}

} // namespace aster
