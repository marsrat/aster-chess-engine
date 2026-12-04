#include "neural_eval.hpp"
#include "chess.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace aster {
namespace {

struct Weights {
    bool ok = false;
    bool residual = false;
    std::vector<std::int16_t> bias;
    std::vector<std::int16_t> embed;
    std::vector<std::int16_t> psqt;
    std::vector<std::int16_t> l1;
    std::vector<std::int16_t> l1col;
    std::vector<std::int32_t> l1b;
    std::vector<std::int16_t> l2w;
    std::vector<std::int16_t> shared;
    std::int32_t l2b = 0;
};

int trunc_div(int value, int divisor) {
    return value / divisor;
}

void add_row(std::int32_t* acc, const std::int16_t* row) {
#if defined(__AVX2__)
    for (int i = 0; i < kHalfKpHidden; i += 8) {
        const __m256i sum = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i));
        const __m256i wide = _mm256_cvtepi16_epi32(packed);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi32(sum, wide));
    }
#else
    for (int i = 0; i < kHalfKpHidden; ++i) acc[i] += row[i];
#endif
}

void sub_row(std::int32_t* acc, const std::int16_t* row) {
#if defined(__AVX2__)
    for (int i = 0; i < kHalfKpHidden; i += 8) {
        const __m256i sum = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i));
        const __m256i wide = _mm256_cvtepi16_epi32(packed);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi32(sum, wide));
    }
#else
    for (int i = 0; i < kHalfKpHidden; ++i) acc[i] -= row[i];
#endif
}

std::int32_t dot(const std::int16_t* activated, const std::int16_t* weight, int count) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256i left = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(activated + i)));
        const __m256i right = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + i)));
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(left, right));
    }
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    std::int32_t sum = lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
    for (; i < count; ++i) sum += activated[i] * weight[i];
    return sum;
#else
    std::int32_t sum = 0;
    for (int i = 0; i < count; ++i) sum += activated[i] * weight[i];
    return sum;
#endif
}

bool read_exact(std::ifstream& in, void* data, std::size_t bytes) {
    in.read(reinterpret_cast<char*>(data), std::streamsize(bytes));
    return bool(in) && std::size_t(in.gcount()) == bytes;
}

template<class T>
bool read_vec(std::ifstream& in, std::vector<T>& out, std::size_t count) {
    out.resize(count);
    return read_exact(in, out.data(), count * sizeof(T));
}

Weights load_file(const std::string& path) {
    Weights w;
    std::ifstream in(path, std::ios::binary);
    if (!in) return w;
    char magic[8]{};
    std::int32_t hidden = 0, l2 = 0, nfeat = 0, qa = 0, qb = 0, qs = 0;
    if (!read_exact(in, magic, 8)) return w;
    if (std::memcmp(magic, "ASTERN3", 8) == 0) w.residual = true;
    else if (std::memcmp(magic, "ASTERN2", 8) != 0) return w;
    if (!read_exact(in, &hidden, 4) || !read_exact(in, &l2, 4) || !read_exact(in, &nfeat, 4) ||
        !read_exact(in, &qa, 4) || !read_exact(in, &qb, 4) || !read_exact(in, &qs, 4))
        return w;
    if (hidden != kHalfKpHidden || l2 != kHalfKpL2 || nfeat != kHalfKpFeatures ||
        qa != kHalfKpQa || qb != kHalfKpQb || qs != kHalfKpQs)
        return w;
    if (!read_vec(in, w.bias, hidden) || !read_vec(in, w.embed, std::size_t(nfeat) * hidden) ||
        !read_vec(in, w.psqt, nfeat) || !read_vec(in, w.l1, std::size_t(l2) * 2 * hidden) ||
        !read_vec(in, w.l1b, l2) ||         !read_vec(in, w.l2w, l2) || !read_exact(in, &w.l2b, 4) ||
        !read_vec(in, w.shared, kHalfKpShared))
        return w;
    char extra;
    in.read(&extra, 1);
    if (in.gcount() != 0) return w;
    // Columns make a clipped input one contiguous update of the 64 outputs.
    w.l1col.resize(w.l1.size());
    for (int out = 0; out < kHalfKpL2; ++out)
        for (int input = 0; input < 2 * kHalfKpHidden; ++input)
            w.l1col[input * kHalfKpL2 + out] = w.l1[out * (2 * kHalfKpHidden) + input];
    w.ok = true;
    return w;
}

std::string exe_nnue_path() {
#ifdef _WIN32
    char buffer[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
    if (!n || n >= MAX_PATH) return {};
    std::string path(buffer, buffer + n);
    const auto slash = path.find_last_of("\\/");
    if (slash == std::string::npos) return "nnue.bin";
    return path.substr(0, slash + 1) + "nnue.bin";
#else
    return {};
#endif
}

const Weights& weights() {
    static const Weights loaded = [] {
        const std::string beside = exe_nnue_path();
        if (!beside.empty()) {
            Weights w = load_file(beside);
            if (w.ok) return w;
        }
#ifdef ASTER_NNUE_PATH
        Weights w = load_file(ASTER_NNUE_PATH);
        if (w.ok) return w;
#endif
        return load_file("nnue.bin");
    }();
    return loaded;
}

struct View {
    std::array<std::int32_t, kHalfKpHidden> acc{};
    int psqt = 0;
    int king = -1;
    bool live = false;
};

struct Cache {
    const Weights* net = nullptr;
    View views[2];
    uint64_t pieces[13]{};
    int rights = 0;
    int placement = 0;

    void place(Piece piece, uint64_t squares, int sign) {
        const int type = type_of(piece) - 1;
        while (squares) {
            const int square = pop_lsb(squares);
            const int oriented = color_of(piece) == WHITE ? square : square ^ 56;
            int delta = net->shared[type * 64 + oriented];
            if (color_of(piece) == BLACK) delta = -delta;
            placement += sign * delta;
        }
    }

    void add_feature(View& view, int feature, int sign) const {
        const std::int16_t* row = net->embed.data() + std::size_t(feature) * kHalfKpHidden;
        if (sign > 0) {
            add_row(view.acc.data(), row);
            view.psqt += net->psqt[feature];
        } else {
            sub_row(view.acc.data(), row);
            view.psqt -= net->psqt[feature];
        }
    }

    void adjust(Side side, Piece piece, uint64_t squares, int sign) {
        View& view = views[side];
        while (squares) {
            const int square = pop_lsb(squares);
            const int feature = halfkp_piece_feature(side, view.king, color_of(piece), type_of(piece), square);
            if (feature >= 0) add_feature(view, feature, sign);
        }
    }

    void apply_rights(Side side, int old_rights, int new_rights) {
        int changed = old_rights ^ new_rights;
        while (changed) {
            uint64_t bits = uint64_t(changed);
            const int bit = pop_lsb(bits);
            changed = int(bits);
            const int sign = (new_rights & (1 << bit)) ? 1 : -1;
            add_feature(views[side], halfkp_castle_feature(side, bit), sign);
        }
    }

    void refresh(Side side, const Position& pos) {
        View& view = views[side];
        view.acc.fill(0);
        for (int i = 0; i < kHalfKpHidden; ++i) view.acc[i] = net->bias[i];
        view.psqt = 0;
        view.king = pos.king[side];
        view.live = true;
        for (int piece = WP; piece <= BK; ++piece)
            adjust(side, Piece(piece), pos.bb[piece], +1);
        apply_rights(side, 0, pos.rights);
    }

    void update(const Position& pos) {
        bool rebuild[2];
        for (int side = 0; side < 2; ++side) {
            rebuild[side] = !views[side].live || views[side].king != pos.king[side];
            if (rebuild[side]) refresh(Side(side), pos);
        }
        for (int piece = WP; piece <= BK; ++piece) {
            const uint64_t next = pos.bb[piece];
            const uint64_t previous = pieces[piece];
            if (next == previous) continue;
            const uint64_t added = next & ~previous;
            const uint64_t removed = previous & ~next;
            place(Piece(piece), added, +1);
            place(Piece(piece), removed, -1);
            for (int side = 0; side < 2; ++side) {
                if (rebuild[side]) continue;
                adjust(Side(side), Piece(piece), added, +1);
                adjust(Side(side), Piece(piece), removed, -1);
            }
            pieces[piece] = next;
        }
        if (rights != pos.rights) {
            for (int side = 0; side < 2; ++side)
                if (!rebuild[side]) apply_rights(Side(side), rights, pos.rights);
            rights = pos.rights;
        }
    }

    void add_column(std::int32_t* mix, const std::int16_t* column, int scale) const {
#ifdef __AVX2__
        const __m256i factor = _mm256_set1_epi32(scale);
        for (int out = 0; out < kHalfKpL2; out += 8) {
            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(column + out));
            const __m256i weight = _mm256_cvtepi16_epi32(packed);
            const __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mix + out));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(mix + out),
                                _mm256_add_epi32(acc, _mm256_mullo_epi32(weight, factor)));
        }
#else
        for (int out = 0; out < kHalfKpL2; ++out) mix[out] += scale * column[out];
#endif
    }

    int score(Side side) const {
        const int us = side;
        const int them = us ^ 1;
        std::int32_t mix[kHalfKpL2];
        std::copy(net->l1b.begin(), net->l1b.end(), mix);
        const std::int32_t* perspectives[2] = {views[us].acc.data(), views[them].acc.data()};
        for (int half = 0; half < 2; ++half) {
            const std::int32_t* acc = perspectives[half];
            const std::int16_t* columns = net->l1col.data() + half * kHalfKpHidden * kHalfKpL2;
            for (int i = 0; i < kHalfKpHidden; ++i) {
                int value = acc[i];
                if (value <= 0) continue;
                if (value > kHalfKpQa) value = kHalfKpQa;
                add_column(mix, columns + i * kHalfKpL2, value);
            }
        }
        std::int16_t packed[kHalfKpL2];
        for (int out = 0; out < kHalfKpL2; ++out) {
            int value = trunc_div(mix[out], kHalfKpQb);
            if (value < 0) value = 0;
            if (value > kHalfKpQa) value = kHalfKpQa;
            packed[out] = std::int16_t(value);
        }
        const std::int32_t mixed = net->l2b + dot(packed, net->l2w.data(), kHalfKpL2);
        int cp = trunc_div(mixed, kHalfKpQa * kHalfKpQs) + views[us].psqt;
        cp += side == WHITE ? placement : -placement;
        return std::clamp(cp, -8000, 8000);
    }
};

} // namespace

bool neural_ready() { return weights().ok; }

bool neural_residual() { return weights().ok && weights().residual; }

int evaluate_neural(const Position& pos) {
    const Weights& net = weights();
    if (!net.ok || pos.king[WHITE] < 0 || pos.king[BLACK] < 0) return 0;
    static thread_local Cache cache;
    cache.net = &net;
    cache.update(pos);
    return cache.score(pos.side);
}

} // namespace aster
