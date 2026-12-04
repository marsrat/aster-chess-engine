#include "move_policy.hpp"
#include "nnue_accumulator.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aster {
namespace {

constexpr int lanes = 32;
constexpr int codes = 64 * 64;
constexpr int activation_scale = 256;
constexpr int dot_scale = 8 * activation_scale;
constexpr char header[] = {'A', 'S', 'T', 'E', 'R', 'Q', '1', '\0'};
using Feature = std::array<std::int16_t, lanes>;
using Context = std::array<std::int16_t, 2 * lanes>;

struct PolicyNetwork {
    std::vector<Feature> weights;
    std::vector<Context> moves;
    Feature biases{};
    std::array<std::array<std::int16_t, codes>, 3> priors{};

    PolicyNetwork() {
        const char* path = std::getenv("ASTER_MOVE_POLICY");
        if (!path || !*path) return;
        std::ifstream input(path, std::ios::binary);
        std::array<char, sizeof(header)> actual{};
        input.read(actual.data(), actual.size());
        if (!input || !std::equal(actual.begin(), actual.end(), header))
            throw std::runtime_error("Invalid ASTER_MOVE_POLICY header");
        const auto read = [&input](auto* data, std::size_t bytes) {
            input.read(reinterpret_cast<char*>(data), bytes);
        };
        weights.resize(1 + nnue::king_buckets * nnue::features);
        moves.resize(codes);
        read(weights.data(), weights.size() * sizeof(Feature));
        read(biases.data(), sizeof(biases));
        read(moves.data(), moves.size() * sizeof(Context));
        read(priors.data(), sizeof(priors));
        if (!input || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Invalid ASTER_MOVE_POLICY length");

        const auto bounded = [](const auto& values) {
            return std::all_of(values.begin(), values.end(), [](int value) { return value >= -8192 && value <= 8192; });
        };
        if (!std::all_of(weights[0].begin(), weights[0].end(), [](int value) { return value == 0; }) ||
            !std::all_of(weights.begin(), weights.end(), bounded) || !bounded(biases) ||
            !std::all_of(moves.begin(), moves.end(), bounded) || !std::all_of(priors.begin(), priors.end(), bounded))
            throw std::runtime_error("ASTER_MOVE_POLICY weights exceed the supported range");
    }
};

const PolicyNetwork& network() {
    static const PolicyNetwork result;
    return result;
}

int dot(const Context& left, const Context& right) {
#if defined(__AVX2__)
    __m256i totals = _mm256_setzero_si256();
    for (int i = 0; i < 2 * lanes; i += 16) {
        const auto l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(left.data() + i));
        const auto r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(right.data() + i));
        totals = _mm256_add_epi32(totals, _mm256_madd_epi16(l, r));
    }
    const auto halves = _mm_add_epi32(_mm256_castsi256_si128(totals), _mm256_extracti128_si256(totals, 1));
    const auto pairs = _mm_add_epi32(halves, _mm_srli_si128(halves, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128(pairs, 4)));
#else
    int result = 0;
    for (int i = 0; i < 2 * lanes; ++i) result += left[i] * right[i];
    return result;
#endif
}

} // namespace

bool quiet_policy_available() {
    return !network().weights.empty();
}

QuietMovePolicy::QuietMovePolicy(const Position& pos) {
    const auto& net = network();
    if (net.weights.empty()) return;
    const int pieces = popcount(pos.occ[WHITE] | pos.occ[BLACK]);
    const int phase = int(pieces >= 14) + int(pieces >= 24);
    transform = nnue::transform_for(pos, pos.side);
    move_weights = net.moves.data();
    prior = net.priors[phase].data();
    const auto* rows = net.weights.data() + 1;
    const auto& own = nnue::accumulator<std::int32_t>(pos, net.biases, rows, pos.side);
    const auto& opp = nnue::accumulator<std::int32_t>(pos, net.biases, rows, opposite(pos.side));
    for (int i = 0; i < lanes; ++i) {
        active[i] = std::int16_t(std::clamp(own[i], 0, activation_scale));
        active[i + lanes] = std::int16_t(std::clamp(opp[i], 0, activation_scale));
    }
}

int QuietMovePolicy::score(Move move) const {
    if (!move_weights) return 0;
    const int code = (from_sq(move) ^ transform) + 64 * (to_sq(move) ^ transform);
    return prior[code] * dot_scale + dot(active, move_weights[code]);
}

} // namespace aster
