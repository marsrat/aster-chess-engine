#include "nnue_v2.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aster::nnue_v2 {
namespace {

constexpr char kMagicV2[8] = {'A', 'S', 'T', 'E', 'R', 'N', '2', '\0'};
constexpr char kMagicV3[8] = {'A', 'S', 'T', 'E', 'R', 'N', '3', '\0'};
constexpr char kMagicV4[8] = {'A', 'S', 'T', 'E', 'R', 'N', '4', '\0'};
constexpr int kQA = 255;
constexpr int kQB = 64;
constexpr int kHalfHidden = kHidden / 2;

struct alignas(64) NetworkV2 {
    bool loaded = false;
    bool is_pairwise = false;
    bool is_v4 = false;
    bool pairwise_heads_safe[kOutputBuckets][2]{};
    bool standard_heads_safe[kOutputBuckets][2]{};
    int features_per_bucket = kFeaturesPerBucket;
    std::uint32_t eval_scale = 400;
    alignas(64) std::int16_t ft_biases[kHidden]{};
    alignas(64) std::int16_t ft_weights[kTotalFeaturesV4][kHidden]{};
    alignas(32) std::int16_t psqt_weights[kTotalFeaturesV4][kOutputBuckets]{};
    alignas(64) std::int16_t heads[kOutputBuckets][2][kHidden]{};
    alignas(64) std::int16_t heads_pw[kOutputBuckets][2][kHalfHidden]{};
    alignas(32) std::int32_t output_biases[kOutputBuckets]{};

    // ASTERN4 deep cross-perspective sparse layers
    alignas(64) std::int8_t l1_weights[kOutputBuckets][256][16][4]{};
    alignas(32) std::int32_t l1_biases[kOutputBuckets][16]{};
    alignas(32) std::int8_t l2_weights[kOutputBuckets][32][16]{};
    alignas(32) std::int32_t l2_biases[kOutputBuckets][32]{};
    alignas(32) std::int16_t l3_weights[kOutputBuckets][32]{};
    alignas(32) std::int32_t l3_biases[kOutputBuckets]{};

    NetworkV2() {
        const char* path = std::getenv("ASTER_NNUE_V2");
        if (!path || !*path) path = std::getenv("ASTER_BUCKET_NETWORK");
        if (!path || !*path) return;

        std::ifstream input(path, std::ios::binary);
        if (!input) return;
        char hdr[8]{};
        input.read(hdr, sizeof(hdr));
        if (!input) return;
        const bool v2 = std::equal(hdr, hdr + 8, kMagicV2);
        const bool v3 = std::equal(hdr, hdr + 8, kMagicV3);
        const bool v4 = std::equal(hdr, hdr + 8, kMagicV4);
        if (!v2 && !v3 && !v4) return;
        is_pairwise = v3;
        is_v4 = v4;
        features_per_bucket = v4 ? kFeaturesPerBucketV4 : kFeaturesPerBucket;

        std::uint32_t hidden = 0, file_scale = 400;
        if (v4) {
            std::uint32_t kb = 0, fpb = 0;
            input.read(reinterpret_cast<char*>(&hidden), sizeof(hidden));
            input.read(reinterpret_cast<char*>(&kb), sizeof(kb));
            input.read(reinterpret_cast<char*>(&fpb), sizeof(fpb));
            input.read(reinterpret_cast<char*>(&file_scale), sizeof(file_scale));
            if (!input || hidden != kHidden || kb != kKingBuckets || fpb != kFeaturesPerBucketV4)
                throw std::runtime_error("Unsupported ASTERN4 header");
        } else {
            input.read(reinterpret_cast<char*>(&hidden), sizeof(hidden));
            input.read(reinterpret_cast<char*>(&file_scale), sizeof(file_scale));
            if (!input || hidden != kHidden)
                throw std::runtime_error("Unsupported ASTERN2/3 hidden dimension");
        }
        eval_scale = file_scale;
        if (const char* ov = std::getenv("ASTER_NNUE_SCALE")) {
            int custom = 0;
            const std::string_view sv(ov);
            const auto res = std::from_chars(ov, ov + sv.size(), custom);
            if (res.ec == std::errc{} && res.ptr == ov + sv.size() && custom >= 50 && custom <= 1200)
                eval_scale = custom;
        }

        const std::size_t feat_rows = v4 ? kTotalFeaturesV4 : kTotalFeatures;
        input.read(reinterpret_cast<char*>(ft_biases), sizeof(ft_biases));
        input.read(reinterpret_cast<char*>(ft_weights), std::streamsize(feat_rows * sizeof(ft_weights[0])));
        input.read(reinterpret_cast<char*>(psqt_weights), std::streamsize(feat_rows * sizeof(psqt_weights[0])));
        if (v4) {
            input.read(reinterpret_cast<char*>(l1_weights), sizeof(l1_weights));
            input.read(reinterpret_cast<char*>(l1_biases), sizeof(l1_biases));
            input.read(reinterpret_cast<char*>(l2_weights), sizeof(l2_weights));
            input.read(reinterpret_cast<char*>(l2_biases), sizeof(l2_biases));
            input.read(reinterpret_cast<char*>(l3_weights), sizeof(l3_weights));
            input.read(reinterpret_cast<char*>(l3_biases), sizeof(l3_biases));
        } else {
            if (is_pairwise)
                input.read(reinterpret_cast<char*>(heads_pw), sizeof(heads_pw));
            else
                input.read(reinterpret_cast<char*>(heads), sizeof(heads));
            input.read(reinterpret_cast<char*>(output_biases), sizeof(output_biases));
        }
        if (!input || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Corrupt or truncated ASTERN2/3/4 file");
        if (is_pairwise) {
            for (int b = 0; b < kOutputBuckets; ++b)
                for (int side = 0; side < 2; ++side) {
                    std::int64_t positive = 0, negative = 0;
                    bool narrow = true;
                    for (int i = 0; i < kHalfHidden; ++i) {
                        const std::int16_t w = heads_pw[b][side][i];
                        narrow &= (w >= -128 && w <= 127);
                        (w >= 0 ? positive : negative) += std::int64_t(w >= 0 ? w : -std::int32_t(w)) * kQA * kQA;
                    }
                    pairwise_heads_safe[b][side] = narrow && positive <= INT32_MAX && negative <= std::int64_t(INT32_MAX) + 1;
                }
        } else if (!is_v4) {
            for (int b = 0; b < kOutputBuckets; ++b)
                for (int side = 0; side < 2; ++side) {
                    std::int64_t positive = 0, negative = 0;
                    bool narrow = true;
                    for (int i = 0; i < kHidden; ++i) {
                        const std::int16_t w = heads[b][side][i];
                        narrow &= (w >= -128 && w <= 127);
                        (w >= 0 ? positive : negative) += std::int64_t(w >= 0 ? w : -std::int32_t(w)) * kQA * kQA;
                    }
                    standard_heads_safe[b][side] = narrow && positive <= INT32_MAX && negative <= std::int64_t(INT32_MAX) + 1;
                }
        }
        loaded = true;
    }
};

const NetworkV2& net() {
    static const std::unique_ptr<NetworkV2> instance = std::make_unique<NetworkV2>();
    return *instance;
}

inline int transform_of(const Position& pos, Side c) {
    return (c == BLACK ? 56 : 0) ^ ((pos.king[c] & 4) ? 7 : 0);
}

inline int king_bucket_of(int king_sq, int tr) {
    const int rel = king_sq ^ tr;
    return 4 * std::min(3, rel >> 3) + (rel & 7);
}

inline int feature_index(Side c, int tr, int kb, Piece pc, int sq) {
    const int piece_rel = (int(pc) - int(WP) + 6 * int(c)) % 12;
    return kb * net().features_per_bucket + piece_rel * 64 + (sq ^ tr);
}

inline int castle_feature_index(Side c, int tr, int kb, int right) {
    return kb * kFeaturesPerBucketV4 + 768 + (right ^ (2 * int(c)) ^ (tr & 1));
}

#if defined(__AVX2__)
inline int hsum_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i s1 = _mm_add_epi32(lo, hi);
    const __m128i s2 = _mm_add_epi32(s1, _mm_srli_si128(s1, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_srli_si128(s2, 4)));
}
#endif

inline void apply_fused(const std::int16_t* prev_acc, std::int16_t* dst_acc,
                        const std::int32_t* prev_psqt, std::int32_t* dst_psqt,
                        int n_sub, const int* s_feat, int n_add, const int* a_feat) {
    const auto& n = net();
    const std::int16_t* sw0 = n.ft_weights[s_feat[0]];
    const std::int16_t* sw1 = n_sub > 1 ? n.ft_weights[s_feat[1]] : nullptr;
    const std::int16_t* aw0 = n.ft_weights[a_feat[0]];
    const std::int16_t* aw1 = n_add > 1 ? n.ft_weights[a_feat[1]] : nullptr;
#if defined(__AVX2__)
    static_assert(kHidden % 64 == 0);
    if (n_sub == 1 && n_add == 1) {
        for (int i = 0; i < kHidden; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 48));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 48)));

            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 48), v3);
        }
    } else if (n_sub == 2 && n_add == 1) {
        for (int i = 0; i < kHidden; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 48));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 48)));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 48)));

            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 48), v3);
        }
    } else {
        for (int i = 0; i < kHidden; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_acc + i + 48));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw0 + i + 48)));

            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(sw1 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw0 + i + 48)));

            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw1 + i)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw1 + i + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw1 + i + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(aw1 + i + 48)));

            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 48), v3);
        }
    }
    __m256i pa = _mm256_load_si256(reinterpret_cast<const __m256i*>(prev_psqt));
    pa = _mm256_sub_epi32(pa, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(n.psqt_weights[s_feat[0]]))));
    if (n_sub > 1)
        pa = _mm256_sub_epi32(pa, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(n.psqt_weights[s_feat[1]]))));
    pa = _mm256_add_epi32(pa, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(n.psqt_weights[a_feat[0]]))));
    if (n_add > 1)
        pa = _mm256_add_epi32(pa, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(n.psqt_weights[a_feat[1]]))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst_psqt), pa);
#else
    for (int i = 0; i < kHidden; ++i) {
        int v = prev_acc[i] - sw0[i] + aw0[i];
        if (n_sub > 1) v -= sw1[i];
        if (n_add > 1) v += aw1[i];
        dst_acc[i] = std::int16_t(v);
    }
    for (int b = 0; b < kOutputBuckets; ++b) {
        int p = prev_psqt[b] - n.psqt_weights[s_feat[0]][b] + n.psqt_weights[a_feat[0]][b];
        if (n_sub > 1) p -= n.psqt_weights[s_feat[1]][b];
        if (n_add > 1) p += n.psqt_weights[a_feat[1]][b];
        dst_psqt[b] = p;
    }
#endif
}

void apply_castling_delta(std::int16_t* dst_acc, std::int32_t* dst_psqt,
                          std::uint8_t prev_rights, std::uint8_t cur_rights,
                          Side c, int tr, int kb) {
    const auto& n = net();
    uint64_t changed = uint64_t(prev_rights ^ cur_rights);
    while (changed) {
        const int right = pop_lsb(changed);
        const int feat = castle_feature_index(c, tr, kb, right);
        const bool add = (cur_rights & (1u << right)) != 0;
        const std::int16_t* w = n.ft_weights[feat];
#if defined(__AVX2__)
        for (int i = 0; i < kHidden; i += 64) {
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst_acc + i));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst_acc + i + 16));
            __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst_acc + i + 32));
            __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst_acc + i + 48));
            const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
            const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16));
            const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32));
            const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48));
            if (add) {
                v0 = _mm256_add_epi16(v0, w0); v1 = _mm256_add_epi16(v1, w1);
                v2 = _mm256_add_epi16(v2, w2); v3 = _mm256_add_epi16(v3, w3);
            } else {
                v0 = _mm256_sub_epi16(v0, w0); v1 = _mm256_sub_epi16(v1, w1);
                v2 = _mm256_sub_epi16(v2, w2); v3 = _mm256_sub_epi16(v3, w3);
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst_acc + i + 48), v3);
        }
        __m256i pa = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst_psqt));
        const __m256i pw = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(n.psqt_weights[feat])));
        pa = add ? _mm256_add_epi32(pa, pw) : _mm256_sub_epi32(pa, pw);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_psqt), pa);
#else
        for (int i = 0; i < kHidden; ++i)
            dst_acc[i] = std::int16_t(add ? (dst_acc[i] + w[i]) : (dst_acc[i] - w[i]));
        for (int b = 0; b < kOutputBuckets; ++b)
            dst_psqt[b] += add ? n.psqt_weights[feat][b] : -n.psqt_weights[feat][b];
#endif
    }
}

void refresh_finny(FinnySlot& slot, const Position& pos, Side c, int tr, int kb) {
    const auto& n = net();
    if (!slot.valid) {
        std::memcpy(slot.acc, n.ft_biases, sizeof(slot.acc));
        std::memset(slot.psqt, 0, sizeof(slot.psqt));
        std::memset(slot.bb, 0, sizeof(slot.bb));
        slot.rights = 0;
        slot.valid = true;
    }
    int removed_feats[40]{};
    int added_feats[40]{};
    int n_rem = 0, n_add = 0;
    for (int p = WP; p <= BK; ++p) {
        const uint64_t next = pos.bb[p];
        const uint64_t prev = slot.bb[p];
        if (prev == next) continue;
        uint64_t removed = prev & ~next;
        uint64_t added = next & ~prev;
        while (removed)
            removed_feats[n_rem++] = feature_index(c, tr, kb, Piece(p), pop_lsb(removed));
        while (added)
            added_feats[n_add++] = feature_index(c, tr, kb, Piece(p), pop_lsb(added));
        slot.bb[p] = next;
    }
    if (n.is_v4 && slot.rights != std::uint8_t(pos.rights)) {
        uint64_t changed = uint64_t(slot.rights ^ std::uint8_t(pos.rights));
        while (changed) {
            const int right = pop_lsb(changed);
            const int feat = castle_feature_index(c, tr, kb, right);
            if (pos.rights & (1 << right)) added_feats[n_add++] = feat;
            else removed_feats[n_rem++] = feat;
        }
        slot.rights = std::uint8_t(pos.rights);
    }
    if (!n_rem && !n_add) return;
#if defined(__AVX2__)
    static_assert(kHidden % 128 == 0);
    for (int off = 0; off < kHidden; off += 128) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 48));
        __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 64));
        __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 80));
        __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 96));
        __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.acc + off + 112));
        for (int k = 0; k < n_rem; ++k) {
            const std::int16_t* w = n.ft_weights[removed_feats[k]] + off;
            r0 = _mm256_sub_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0)));
            r1 = _mm256_sub_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_sub_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_sub_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
            r4 = _mm256_sub_epi16(r4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
            r5 = _mm256_sub_epi16(r5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
            r6 = _mm256_sub_epi16(r6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
            r7 = _mm256_sub_epi16(r7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
        }
        for (int k = 0; k < n_add; ++k) {
            const std::int16_t* w = n.ft_weights[added_feats[k]] + off;
            r0 = _mm256_add_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 0)));
            r1 = _mm256_add_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_add_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_add_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
            r4 = _mm256_add_epi16(r4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
            r5 = _mm256_add_epi16(r5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
            r6 = _mm256_add_epi16(r6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
            r7 = _mm256_add_epi16(r7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 0), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 48), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 64), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 80), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 96), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(slot.acc + off + 112), r7);
    }
    __m256i pa = _mm256_load_si256(reinterpret_cast<const __m256i*>(slot.psqt));
    for (int k = 0; k < n_rem; ++k)
        pa = _mm256_sub_epi32(pa, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(n.psqt_weights[removed_feats[k]]))));
    for (int k = 0; k < n_add; ++k)
        pa = _mm256_add_epi32(pa, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(n.psqt_weights[added_feats[k]]))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(slot.psqt), pa);
#else
    for (int k = 0; k < n_rem; ++k) {
        const std::int16_t* w = n.ft_weights[removed_feats[k]];
        for (int i = 0; i < kHidden; ++i) slot.acc[i] = std::int16_t(slot.acc[i] - w[i]);
        for (int b = 0; b < kOutputBuckets; ++b) slot.psqt[b] -= n.psqt_weights[removed_feats[k]][b];
    }
    for (int k = 0; k < n_add; ++k) {
        const std::int16_t* w = n.ft_weights[added_feats[k]];
        for (int i = 0; i < kHidden; ++i) slot.acc[i] = std::int16_t(slot.acc[i] + w[i]);
        for (int b = 0; b < kOutputBuckets; ++b) slot.psqt[b] += n.psqt_weights[added_feats[k]][b];
    }
#endif
}

void ensure_side(EvaluatorContext& ctx, int acc_ply, const Position& pos, Side c) {
    AccState& target = ctx.stack[acc_ply];
    if (target.computed[c]) return;

    const int tr = target.transform[c];
    const int kb = target.bucket[c];
    int base = acc_ply;
    while (base > 0 && !ctx.stack[base].computed[c]) {
        if (ctx.stack[base].transform[c] != tr || ctx.stack[base].bucket[c] != kb) {
            FinnySlot& slot = ctx.finny[c][(tr >> 2) & 1][kb];
            refresh_finny(slot, pos, c, tr, kb);
            std::memcpy(target.side[c], slot.acc, sizeof(target.side[c]));
            std::memcpy(target.psqt[c], slot.psqt, sizeof(target.psqt[c]));
            target.computed[c] = true;
            return;
        }
        --base;
    }
    if (!ctx.stack[base].computed[c] ||
        ctx.stack[base].transform[c] != tr ||
        ctx.stack[base].bucket[c] != kb) {
        FinnySlot& slot = ctx.finny[c][(tr >> 2) & 1][kb];
        refresh_finny(slot, pos, c, tr, kb);
        std::memcpy(target.side[c], slot.acc, sizeof(target.side[c]));
        std::memcpy(target.psqt[c], slot.psqt, sizeof(target.psqt[c]));
        target.computed[c] = true;
        return;
    }
    for (int p = base + 1; p <= acc_ply; ++p) {
        const AccState& prev = ctx.stack[p - 1];
        AccState& cur = ctx.stack[p];
        if (cur.transform[c] != tr || cur.bucket[c] != kb) {
            // Unreachable unless base loop missed mismatch; fallback safe refresh
            FinnySlot& slot = ctx.finny[c][(tr >> 2) & 1][kb];
            refresh_finny(slot, pos, c, tr, kb);
            std::memcpy(target.side[c], slot.acc, sizeof(target.side[c]));
            std::memcpy(target.psqt[c], slot.psqt, sizeof(target.psqt[c]));
            target.computed[c] = true;
            return;
        }
        int s_feat[2]{};
        int a_feat[2]{};
        for (int i = 0; i < cur.delta.n_sub; ++i)
            s_feat[i] = feature_index(c, tr, kb, cur.delta.sub_pc[i], cur.delta.sub_sq[i]);
        for (int i = 0; i < cur.delta.n_add; ++i)
            a_feat[i] = feature_index(c, tr, kb, cur.delta.add_pc[i], cur.delta.add_sq[i]);
        apply_fused(prev.side[c], cur.side[c], prev.psqt[c], cur.psqt[c],
                    cur.delta.n_sub, s_feat, cur.delta.n_add, a_feat);
        if (net().is_v4 && cur.rights != prev.rights)
            apply_castling_delta(cur.side[c], cur.psqt[c], prev.rights, cur.rights, c, tr, kb);
        cur.computed[c] = true;
    }
}

std::int64_t dot_screlu(const std::int16_t* acc, const std::int16_t* head, bool safe) {
    if (!safe) {
        std::int64_t total = 0;
        for (int i = 0; i < kHidden; ++i) {
            const std::int64_t v = std::clamp<int>(acc[i], 0, kQA);
            total += v * v * head[i];
        }
        return total;
    }
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(kQA);
    __m256i sum0 = zero, sum1 = zero, sum2 = zero, sum3 = zero;
    static_assert(kHidden % 64 == 0);
    for (int i = 0; i < kHidden; i += 64) {
        const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16));
        const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 32));
        const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 48));

        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i));
        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i + 16));
        const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i + 32));
        const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i + 48));

        const __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(x0, zero), qa);
        const __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(x1, zero), qa);
        const __m256i v2 = _mm256_min_epi16(_mm256_max_epi16(x2, zero), qa);
        const __m256i v3 = _mm256_min_epi16(_mm256_max_epi16(x3, zero), qa);

        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(v0, w0), v0));
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_mullo_epi16(v1, w1), v1));
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(v2, w2), v2));
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_mullo_epi16(v3, w3), v3));
    }
    return hsum_epi32(_mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3)));
#else
    std::int64_t total = 0;
    for (int i = 0; i < kHidden; ++i) {
        const int v = std::clamp<int>(acc[i], 0, kQA);
        total += v * v * head[i];
    }
    return total;
#endif
}

std::int64_t dot_pairwise_screlu(const std::int16_t* acc, const std::int16_t* head, bool safe) {
    if (!safe) {
        std::int64_t total = 0;
        for (int i = 0; i < kHalfHidden; ++i) {
            const std::int64_t a = std::clamp<int>(acc[i], 0, kQA);
            const std::int64_t b = std::clamp<int>(acc[i + kHalfHidden], 0, kQA);
            total += a * b * head[i];
        }
        return total;
    }
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(kQA);
    __m256i sum0 = zero, sum1 = zero, sum2 = zero, sum3 = zero;
    static_assert(kHalfHidden % 64 == 0);
    for (int i = 0; i < kHalfHidden; i += 64) {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16));
        const __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 32));
        const __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 48));

        const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + kHalfHidden + i));
        const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + kHalfHidden + i + 16));
        const __m256i b2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + kHalfHidden + i + 32));
        const __m256i b3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + kHalfHidden + i + 48));

        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i));
        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i + 16));
        const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i + 32));
        const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(head + i + 48));

        const __m256i va0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qa);
        const __m256i va1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qa);
        const __m256i va2 = _mm256_min_epi16(_mm256_max_epi16(a2, zero), qa);
        const __m256i va3 = _mm256_min_epi16(_mm256_max_epi16(a3, zero), qa);

        const __m256i vb0 = _mm256_min_epi16(_mm256_max_epi16(b0, zero), qa);
        const __m256i vb1 = _mm256_min_epi16(_mm256_max_epi16(b1, zero), qa);
        const __m256i vb2 = _mm256_min_epi16(_mm256_max_epi16(b2, zero), qa);
        const __m256i vb3 = _mm256_min_epi16(_mm256_max_epi16(b3, zero), qa);

        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(va0, w0), vb0));
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_mullo_epi16(va1, w1), vb1));
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(va2, w2), vb2));
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_mullo_epi16(va3, w3), vb3));
    }
    return hsum_epi32(_mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3)));
#else
    int total = 0;
    for (int i = 0; i < kHalfHidden; ++i) {
        const int a = std::clamp<int>(acc[i], 0, kQA);
        const int b = std::clamp<int>(acc[i + kHalfHidden], 0, kQA);
        total += a * b * head[i];
    }
    return total;
#endif
}

inline void quantize_pairwise(const std::int16_t* acc, std::uint8_t* out) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(kQA);
    static_assert(kHalfHidden % 32 == 0);
    for (int j = 0; j < kHalfHidden; j += 32) {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + j));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + j + 16));
        const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + kHalfHidden + j));
        const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + kHalfHidden + j + 16));

        const __m256i va0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qa);
        const __m256i va1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qa);
        const __m256i vb0 = _mm256_min_epi16(_mm256_max_epi16(b0, zero), qa);
        const __m256i vb1 = _mm256_min_epi16(_mm256_max_epi16(b1, zero), qa);

        const __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(va0, vb0), 9);
        const __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(va1, vb1), 9);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + j), packed);
    }
#else
    for (int j = 0; j < kHalfHidden; ++j) {
        const int u = std::clamp<int>(acc[j], 0, kQA);
        const int v = std::clamp<int>(acc[j + kHalfHidden], 0, kQA);
        out[j] = std::uint8_t((u * v) >> 9);
    }
#endif
}

int scale_score(std::int64_t raw, std::uint32_t scale, std::int64_t divisor) {
    // Normal network scales fit the 64-bit product for all supported head sizes.
    if (scale > 1200) {
        const auto limit = 8000 * divisor / scale;
        if (raw > limit) return 8000;
        if (raw < -limit) return -8000;
    }
    return int(std::clamp<std::int64_t>(raw * scale / divisor, -8000, 8000));
}

int eval_v4(const std::int16_t* own_acc, const std::int16_t* opp_acc,
            const std::int32_t* own_psqt, const std::int32_t* opp_psqt, int b) {
    const auto& n = net();
    alignas(64) std::uint8_t input[kHidden];
    quantize_pairwise(own_acc, input);
    quantize_pairwise(opp_acc, input + kHalfHidden);

    alignas(32) std::int32_t l1_out[16];
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1);
    const auto* input32 = reinterpret_cast<const std::uint32_t*>(input);
    std::uint16_t nnz[256];
    int nnz_count = 0;
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(input32 + i));
        uint64_t mask = uint64_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero)))) ^ 0xFFULL;
        while (mask) {
            const int bit = pop_lsb(mask);
            nnz[nnz_count++] = std::uint16_t(i + bit);
        }
    }
    __m256i acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l1_biases[b][0]));
    __m256i acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l1_biases[b][8]));
    for (int idx = 0; idx < nnz_count; ++idx) {
        const int k = nnz[idx];
        const __m256i in4 = _mm256_set1_epi32(int(input32[k]));
        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l1_weights[b][k][0][0]));
        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l1_weights[b][k][8][0]));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(in4, w0), ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(in4, w1), ones));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(l1_out), acc0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(l1_out + 8), acc1);
#else
    for (int o = 0; o < 16; ++o) l1_out[o] = n.l1_biases[b][o];
    for (int k = 0; k < 256; ++k) {
        if (!input[4 * k] && !input[4 * k + 1] && !input[4 * k + 2] && !input[4 * k + 3]) continue;
        for (int o = 0; o < 16; ++o) {
            int s = 0;
            for (int r = 0; r < 4; ++r)
                s += int(input[4 * k + r]) * int(n.l1_weights[b][k][o][r]);
            l1_out[o] += s;
        }
    }
#endif

    const std::int32_t skip = l1_out[15];
    alignas(16) std::uint8_t h1[16];
    for (int i = 0; i < 15; ++i) {
        const int c = std::clamp(int(l1_out[i] >> 6), 0, 127);
        h1[i] = std::uint8_t((c * c) >> 7);
    }
    h1[15] = 0;

    alignas(32) std::int16_t h2[32];
#if defined(__AVX2__)
    const __m256i h1_256 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(h1)));
    for (int j = 0; j < 32; j += 4) {
        const __m256i w01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l2_weights[b][j][0]));
        const __m256i w23 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l2_weights[b][j + 2][0]));
        const __m256i p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(h1_256, w01), ones);
        const __m256i p23 = _mm256_madd_epi16(_mm256_maddubs_epi16(h1_256, w23), ones);
        const __m256i h12 = _mm256_hadd_epi32(p01, p23);
        const __m256i hsum2 = _mm256_hadd_epi32(h12, h12);
        const __m128i dots = _mm_unpacklo_epi32(_mm256_castsi256_si128(hsum2),
                                                _mm256_extracti128_si256(hsum2, 1));
        const __m128i out4 = _mm_add_epi32(dots, _mm_load_si128(reinterpret_cast<const __m128i*>(&n.l2_biases[b][j])));
        alignas(16) std::int32_t tmp[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(tmp), out4);
        for (int t = 0; t < 4; ++t) {
            const int c = std::clamp(int(tmp[t] >> 6), 0, 127);
            h2[j + t] = std::int16_t((c * c) >> 7);
        }
    }
    const __m256i h2_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(h2));
    const __m256i h2_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(h2 + 16));
    const __m256i w3_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l3_weights[b][0]));
    const __m256i w3_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&n.l3_weights[b][16]));
    const __m256i acc3 = _mm256_add_epi32(_mm256_madd_epi16(h2_0, w3_0),
                                          _mm256_madd_epi16(h2_1, w3_1));
    const std::int64_t nn_raw = std::int64_t(n.l3_biases[b]) + std::int64_t(hsum_epi32(acc3)) + std::int64_t(skip);
#else
    for (int j = 0; j < 32; ++j) {
        int acc = n.l2_biases[b][j];
        for (int i = 0; i < 16; ++i)
            acc += int(h1[i]) * int(n.l2_weights[b][j][i]);
        const int c = std::clamp(acc >> 6, 0, 127);
        h2[j] = std::int16_t((c * c) >> 7);
    }
    int l3_dot = 0;
    for (int j = 0; j < 32; ++j)
        l3_dot += int(h2[j]) * int(n.l3_weights[b][j]);
    const std::int64_t nn_raw = std::int64_t(n.l3_biases[b]) + std::int64_t(l3_dot) + std::int64_t(skip);
#endif

    const std::int64_t psqt_raw = std::int64_t(own_psqt[b]) - std::int64_t(opp_psqt[b]);
    const std::int64_t unified = nn_raw + psqt_raw * 4LL;
    return scale_score(unified, n.eval_scale, 8128LL);
}

int finish_eval(const std::int16_t* own_acc, const std::int16_t* opp_acc,
                const std::int32_t* own_psqt, const std::int32_t* opp_psqt, int pieces) {
    const auto& n = net();
    const int b = std::clamp((pieces - 2) / 4, 0, kOutputBuckets - 1);
    if (n.is_v4) return eval_v4(own_acc, opp_acc, own_psqt, opp_psqt, b);
    const std::int64_t nn_raw = n.is_pairwise
        ? (dot_pairwise_screlu(own_acc, n.heads_pw[b][0], n.pairwise_heads_safe[b][0])
         + dot_pairwise_screlu(opp_acc, n.heads_pw[b][1], n.pairwise_heads_safe[b][1])
         + std::int64_t(n.output_biases[b]))
        : (dot_screlu(own_acc, n.heads[b][0], n.standard_heads_safe[b][0])
         + dot_screlu(opp_acc, n.heads[b][1], n.standard_heads_safe[b][1])
         + std::int64_t(n.output_biases[b]));
    const std::int64_t psqt_raw = std::int64_t(own_psqt[b]) - std::int64_t(opp_psqt[b]);
    const std::int64_t unified = nn_raw + psqt_raw * 2040LL;
    return scale_score(unified, n.eval_scale, (std::int64_t(kQA) * kQA * kQB));
}

} // namespace

bool available() {
    return net().loaded;
}

void reset_root(EvaluatorContext& ctx, const Position& pos) {
    if (!available()) return;
    AccState& st = ctx.stack[0];
    st.rights = std::uint8_t(pos.rights);
    for (const Side c : {WHITE, BLACK}) {
        const int tr = transform_of(pos, c);
        const int kb = king_bucket_of(pos.king[c], tr);
        st.transform[c] = std::uint8_t(tr);
        st.bucket[c] = std::uint8_t(kb);
        FinnySlot& slot = ctx.finny[c][(tr >> 2) & 1][kb];
        refresh_finny(slot, pos, c, tr, kb);
        std::memcpy(st.side[c], slot.acc, sizeof(st.side[c]));
        std::memcpy(st.psqt[c], slot.psqt, sizeof(st.psqt[c]));
        st.computed[c] = true;
    }
}

void push_move(EvaluatorContext& ctx, int next_acc_ply, const Position& after_pos, Move m, const Undo& u) {
    AccState& st = ctx.stack[next_acc_ply];
    st.computed[0] = false;
    st.computed[1] = false;
    st.rights = std::uint8_t(after_pos.rights);
    for (const Side c : {WHITE, BLACK}) {
        const int tr = transform_of(after_pos, c);
        st.transform[c] = std::uint8_t(tr);
        st.bucket[c] = std::uint8_t(king_bucket_of(after_pos.king[c], tr));
    }
    const Side mover = opposite(after_pos.side);
    const int from = from_sq(m), to = to_sq(m);
    const Piece placed = after_pos.board[to];
    const Piece moved = promotion(m) ? piece_of(mover, PAWN) : placed;

    auto& d = st.delta;
    d.sub_pc[0] = moved;
    d.sub_sq[0] = from;
    d.n_sub = 1;
    d.add_pc[0] = placed;
    d.add_sq[0] = to;
    d.n_add = 1;

    if (u.captured != EMPTY) {
        const int cap_sq = (m & EP) ? (to + (mover == WHITE ? -8 : 8)) : to;
        d.sub_pc[d.n_sub] = u.captured;
        d.sub_sq[d.n_sub] = cap_sq;
        ++d.n_sub;
    } else if (m & CASTLE) {
        const int rfrom = to > from ? from + 3 : from - 4;
        const int rto = (from + to) / 2;
        const Piece rook = piece_of(mover, ROOK);
        d.sub_pc[d.n_sub] = rook;
        d.sub_sq[d.n_sub] = rfrom;
        ++d.n_sub;
        d.add_pc[d.n_add] = rook;
        d.add_sq[d.n_add] = rto;
        ++d.n_add;
    }
}

int evaluate(EvaluatorContext& ctx, int acc_ply, const Position& pos, int piece_count) {
    ensure_side(ctx, acc_ply, pos, WHITE);
    ensure_side(ctx, acc_ply, pos, BLACK);
    const AccState& st = ctx.stack[acc_ply];
    const Side us = pos.side;
    const Side them = opposite(us);
    return finish_eval(st.side[us], st.side[them], st.psqt[us], st.psqt[them], piece_count);
}

int evaluate_standalone(const Position& pos, int piece_count) {
    static thread_local FinnySlot slots[2][2][kKingBuckets];
    const Side us = pos.side;
    const Side them = opposite(us);
    const int tr_u = transform_of(pos, us), kb_u = king_bucket_of(pos.king[us], tr_u);
    const int tr_t = transform_of(pos, them), kb_t = king_bucket_of(pos.king[them], tr_t);
    FinnySlot& su = slots[us][(tr_u >> 2) & 1][kb_u];
    FinnySlot& st = slots[them][(tr_t >> 2) & 1][kb_t];
    refresh_finny(su, pos, us, tr_u, kb_u);
    refresh_finny(st, pos, them, tr_t, kb_t);
    return finish_eval(su.acc, st.acc, su.psqt, st.psqt, piece_count);
}

} // namespace aster::nnue_v2
