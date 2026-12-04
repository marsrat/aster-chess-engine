#include "bucket_eval.hpp"
#include "chess.hpp"
#include "nnue_accumulator.hpp"
#if defined(ASTER_BUCKET_THREATS)
#include "board_threats.hpp"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aster {
namespace {

#ifndef ASTER_BUCKET_WIDTH
#define ASTER_BUCKET_WIDTH 128
#endif
constexpr int hidden = ASTER_BUCKET_WIDTH;
using nnue::king_buckets;
using nnue::features;
constexpr int output_buckets = 8;
constexpr int activation_scale = 127;
constexpr int output_scale = 256;
constexpr int centipawns = 400;
constexpr int material_values[] = {0, 100, 320, 330, 500, 950, 0};
#if defined(ASTER_BUCKET_INTERACTIONS)
constexpr int mix_lanes = 64;
constexpr int mix_hidden = 16;
constexpr int mix_scale = 128;
using MixInput = std::array<std::uint8_t, 2 * mix_lanes>;
using MixWeights = std::array<std::int8_t, 2 * mix_lanes>;
using SerializedMix = std::array<std::array<std::int16_t, 2 * mix_lanes>, mix_hidden>;
using MixHead = std::array<std::int16_t, mix_hidden>;
constexpr char format_version = hidden == 256 ? '3' : '5';
static_assert(hidden == 256 || hidden == 512);
static_assert(2 * activation_scale * 127 <= std::numeric_limits<std::int16_t>::max());
#else
constexpr char format_version = hidden == 128 ? '1' : hidden == 256 ? '2' : '6';
#endif
constexpr char format[] = {'A', 'S', 'T', 'E', 'R', 'B', format_version, '\0'};
#if defined(ASTER_BUCKET_THREATS)
constexpr char threat_format[] = {'A', 'S', 'T', 'E', 'R', 'B', hidden == 256 ? '4' : '7', '\0'};
using ThreatLane = std::array<std::int16_t, 32>;
#endif
static_assert(hidden == 128 || hidden == 256 || hidden == 512);
static_assert(1LL * hidden * activation_scale * activation_scale * output_scale <= std::numeric_limits<int>::max());
using Lane = std::array<std::int16_t, hidden>;

struct Network {
    Lane biases{};
    std::array<Lane, 2 * output_buckets> heads{};
    std::array<std::int16_t, output_buckets> offsets{};
    std::vector<Lane> weights;
    int minimum_pieces = 4;
#if defined(ASTER_BUCKET_INTERACTIONS)
    std::array<MixWeights, mix_hidden> mix{};
    MixHead mix_biases{};
    std::array<MixHead, output_buckets> mix_heads{};
#endif
#if defined(ASTER_BUCKET_THREATS)
    std::vector<ThreatLane> threat_weights;
    std::array<ThreatLane, 2 * output_buckets> threat_heads{};
#endif

    Network() {
        const char* path = std::getenv("ASTER_BUCKET_NETWORK");
        if (!path || !*path) return;
        if (const char* text = std::getenv("ASTER_BUCKET_MIN_PIECES")) {
            const std::string_view value(text);
            const auto end = text + value.size();
            const auto parsed = std::from_chars(text, end, minimum_pieces);
            if (parsed.ec != std::errc{} || parsed.ptr != end || minimum_pieces < 4 || minimum_pieces > 32)
                throw std::runtime_error("ASTER_BUCKET_MIN_PIECES must be an integer from 4 to 32");
        }
        std::ifstream input(path, std::ios::binary);
        std::array<char, sizeof(format)> header{};
        input.read(header.data(), header.size());
        constexpr char v2_magic[8] = {'A', 'S', 'T', 'E', 'R', 'N', '2', '\0'};
        if (input && std::equal(header.begin(), header.end(), v2_magic)) return;
        bool valid_header = std::equal(header.begin(), header.end(), format);
#if defined(ASTER_BUCKET_THREATS)
        const bool with_threats = std::equal(header.begin(), header.end(), threat_format);
        valid_header |= with_threats;
#endif
        if (!input || !valid_header)
            throw std::runtime_error("Invalid ASTER_BUCKET_NETWORK header");
        const auto read = [&input](auto* data, std::size_t bytes) {
            input.read(reinterpret_cast<char*>(data), bytes);
        };
        read(biases.data(), sizeof(biases));
        read(heads.data(), sizeof(heads));
        read(offsets.data(), sizeof(offsets));
        weights.resize(king_buckets * features);
        read(weights.data(), weights.size() * sizeof(Lane));
#if defined(ASTER_BUCKET_INTERACTIONS)
        SerializedMix stored_mix;
        read(stored_mix.data(), sizeof(stored_mix));
        read(mix_biases.data(), sizeof(mix_biases));
        read(mix_heads.data(), sizeof(mix_heads));
#endif
#if defined(ASTER_BUCKET_THREATS)
        if (with_threats) {
            threat_weights.resize(1 + threats::feature_count);
            read(threat_weights.data(), threat_weights.size() * sizeof(ThreatLane));
            read(threat_heads.data(), sizeof(threat_heads));
        }
#endif
        if (!input || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Invalid ASTER_BUCKET_NETWORK length");
        const auto bounded = [](const auto& lane, int limit) {
            return std::all_of(lane.begin(), lane.end(), [limit](int weight) {
                return weight >= -limit && weight <= limit;
            });
        };
        if (!bounded(biases, 1024) ||
            !std::all_of(weights.begin(), weights.end(), [&](const Lane& lane) { return bounded(lane, 255); }) ||
            !std::all_of(heads.begin(), heads.end(), [&](const Lane& lane) { return bounded(lane, 256); }))
            throw std::runtime_error("ASTER_BUCKET_NETWORK weights exceed the supported range");
#if defined(ASTER_BUCKET_INTERACTIONS)
        if (!std::all_of(stored_mix.begin(), stored_mix.end(), [&](const auto& lane) { return bounded(lane, 127); }) ||
            !std::all_of(mix_heads.begin(), mix_heads.end(), [&](const auto& lane) { return bounded(lane, 256); }))
            throw std::runtime_error("ASTER_BUCKET_NETWORK interaction weights exceed the supported range");
        for (std::size_t i = 0; i < mix.size(); ++i)
            std::copy(stored_mix[i].begin(), stored_mix[i].end(), mix[i].begin());
#endif
#if defined(ASTER_BUCKET_THREATS)
        if (!threat_weights.empty() &&
            (!bounded(threat_weights[0], 0) ||
             !std::all_of(threat_weights.begin(), threat_weights.end(), [&](const auto& lane) { return bounded(lane, 255); }) ||
             !std::all_of(threat_heads.begin(), threat_heads.end(), [&](const auto& lane) { return bounded(lane, 256); })))
            throw std::runtime_error("ASTER_BUCKET_NETWORK threat weights exceed the supported range");
#endif
    }
};

const Network& network() {
    static const Network result;
    return result;
}

#if defined(__AVX2__)
int horizontal_sum(__m256i totals) {
    const __m128i halves = _mm_add_epi32(_mm256_castsi256_si128(totals), _mm256_extracti128_si256(totals, 1));
    const __m128i pairs = _mm_add_epi32(halves, _mm_srli_si128(halves, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128(pairs, 4)));
}
#endif

template<std::size_t Width>
int dot(const std::array<std::int16_t, Width>& sum, const std::array<std::int16_t, Width>& head) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i limit = _mm256_set1_epi16(activation_scale);
    __m256i totals = zero;
    for (std::size_t i = 0; i < Width; i += 16) {
        const __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sum.data() + i));
        const __m256i weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(head.data() + i));
        const __m256i active = _mm256_min_epi16(_mm256_max_epi16(values, zero), limit);
        totals = _mm256_add_epi32(totals, _mm256_madd_epi16(_mm256_mullo_epi16(active, active), weights));
    }
    return horizontal_sum(totals);
#else
    int score = 0;
    for (std::size_t i = 0; i < Width; ++i) {
        const int x = std::clamp<int>(sum[i], 0, activation_scale);
        score += x * x * head[i];
    }
    return score;
#endif
}

#if defined(ASTER_BUCKET_THREATS)
int threat_score(const Network& net, const Position& position, int bucket) {
    const auto features = board_threat_features(position);
    int score = 0;
    for (int perspective = 0; perspective < 2; ++perspective) {
        ThreatLane sum{};
        for (const auto feature : features[perspective]) {
            if (feature == 0) break;
            const auto& row = net.threat_weights[feature];
            for (std::size_t i = 0; i < row.size(); ++i)
                sum[i] += row[i];
        }
        score += dot(sum, net.threat_heads[2 * bucket + perspective]);
    }
    return int(std::int64_t(score) * centipawns / (activation_scale * activation_scale * output_scale));
}
#endif

#if defined(ASTER_BUCKET_INTERACTIONS)
int mixed_score(const Network& net, const Lane& own, const Lane& opposite, int bucket) {
    MixInput input;
    for (int i = 0; i < mix_lanes; ++i) {
        input[i] = std::clamp<int>(own[i], 0, activation_scale);
        input[i + mix_lanes] = std::clamp<int>(opposite[i], 0, activation_scale);
    }
    int score = 0;
    for (int unit = 0; unit < mix_hidden; ++unit) {
        int sum = net.mix_biases[unit];
#if defined(__AVX2__)
        __m256i totals = _mm256_setzero_si256();
        const auto ones = _mm256_set1_epi16(1);
        for (int i = 0; i < 2 * mix_lanes; i += 32) {
            const auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input.data() + i));
            const auto weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(net.mix[unit].data() + i));
            const auto product_pairs = _mm256_maddubs_epi16(values, weights);
            totals = _mm256_add_epi32(totals, _mm256_madd_epi16(product_pairs, ones));
        }
        sum += horizontal_sum(totals);
#else
        for (int i = 0; i < 2 * mix_lanes; ++i) sum += input[i] * net.mix[unit][i];
#endif
        const int active = std::clamp((sum + mix_scale / 2) / mix_scale, 0, activation_scale);
        score += active * net.mix_heads[bucket][unit];
    }
    return int(std::int64_t(score) * centipawns / (activation_scale * output_scale));
}
#endif

} // namespace

int bucket_network_weight(int piece_count) {
    const auto& net = network();
    if (net.weights.empty() || piece_count < net.minimum_pieces) return 0;
#if defined(ASTER_BUCKET_PHASE_BLEND)
    if (piece_count < 12) return 0;
    if (piece_count < 20) return 1;
    return piece_count < 28 ? 2 : 3;
#elif defined(ASTER_BUCKET_SMOOTH_TRANSITION)
    return std::min(bucket_full_weight, piece_count - net.minimum_pieces + 1);
#else
    return bucket_full_weight;
#endif
}

int evaluate_bucket_network(const Position& pos, int piece_count) {
    const auto& net = network();
    const int bucket = std::clamp((piece_count - 2) / 4, 0, output_buckets - 1);
    const auto& own = nnue::accumulator(pos, net.biases, net.weights.data(), pos.side);
    const auto& opponent = nnue::accumulator(pos, net.biases, net.weights.data(), opposite(pos.side));
    const auto score = std::int64_t(dot(own, net.heads[2 * bucket])) + dot(opponent, net.heads[2 * bucket + 1]);
    int correction = int(score * centipawns /
                         (activation_scale * activation_scale * output_scale));
#if defined(ASTER_BUCKET_INTERACTIONS)
    correction += mixed_score(net, own, opponent, bucket);
#endif
#if defined(ASTER_BUCKET_THREATS)
    if (!net.threat_weights.empty()) correction += threat_score(net, pos, bucket);
#endif
    int material = 0;
    for (int type = PAWN; type <= QUEEN; ++type) {
        const auto piece = PieceType(type);
        material += material_values[type] * (popcount(pos.bb[piece_of(pos.side, piece)]) -
                                             popcount(pos.bb[piece_of(opposite(pos.side), piece)]));
    }
    return std::clamp(material + correction + net.offsets[bucket], -8000, 8000);
}

} // namespace aster
