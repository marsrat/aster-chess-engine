#include "search.hpp"
#include "nnue_v2.hpp"
#include "syzygy.hpp"
#include "tuning.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <type_traits>

namespace aster {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int MAX_PLY = 96;
constexpr int MATE = 31000;
constexpr int MATE_BOUND = MATE - MAX_PLY;
constexpr int TB_WIN = MATE_BOUND - 150;
constexpr int INF = 32000;
constexpr int HISTORY_LIMIT = 16384;
constexpr int MATERIAL[] = {0, 100, 320, 335, 510, 950, 20000};
using Emitter = std::function<void(const std::string&)>;

auto make_reductions(const TuningParams& params) {
    std::array<std::array<int, 64>, 64> values{};
    const double base = params.lmr_base_x100 / 100.0;
    const double divisor = params.lmr_div_x100 / 100.0;
    for (int d = 1; d < 64; ++d)
        for (int n = 1; n < 64; ++n)
            values[d][n] = int(1024.0 * (base + std::log(double(d)) * std::log(double(n)) / divisor));
    return values;
}

const auto default_reductions = make_reductions(default_tuning);

template<bool runtime_tuning>
const auto& reduction_table() {
    if constexpr (runtime_tuning) {
        static const auto values = make_reductions(active_tuning);
        return values;
    } else {
        return default_reductions;
    }
}

struct KingGeometry {
    std::array<uint64_t, 64> adjacent{};
    std::array<uint64_t, 64> safe_pawn_push{};
    KingGeometry() {
        for (int king = 0; king < 64; ++king) {
            for (int square = 0; square < 64; ++square) {
                const int df = std::abs((square & 7) - (king & 7));
                const int dr = std::abs((square >> 3) - (king >> 3));
                if (std::max(df, dr) == 1) adjacent[king] |= uint64_t(1) << square;
                if (!df || (dr && df != dr)) safe_pawn_push[king] |= uint64_t(1) << square;
            }
        }
    }
};
const KingGeometry king_geometry;

bool quiet(Move m) { return !(m & CAPTURE) && promotion(m) == NONE; }

enum Bound : std::uint8_t { VACANT, UPPER, LOWER, EXACT };
constexpr int EVAL_NONE = 32767;

inline std::uint16_t pack_tt_move(Move m) {
    return std::uint16_t(m & 0x7FFFU);
}

inline Move unpack_tt_move(const Position& pos, std::uint16_t raw) {
    if (!raw) return 0;
    const int from = int(raw & 63);
    const int to = int((raw >> 6) & 63);
    const PieceType promo = PieceType((raw >> 12) & 7);
    if (from == to || promo > QUEEN || promo == PAWN || promo == KING) return 0;
    const Piece pc = pos.board[from];
    if (pc == EMPTY || color_of(pc) != pos.side) return 0;
    const Piece target = pos.board[to];
    if (target != EMPTY && (color_of(target) == pos.side || type_of(target) == KING)) return 0;
    const PieceType pt = type_of(pc);
    const int promo_rank = pos.side == WHITE ? 7 : 0;
    if (promo != NONE && (pt != PAWN || (to >> 3) != promo_rank)) return 0;
    Move flags = (target != EMPTY) ? CAPTURE : 0;
    if (pt == PAWN) {
        const int df = (to & 7) - (from & 7);
        const int dr = (to >> 3) - (from >> 3);
        const int dir = pos.side == WHITE ? 1 : -1;
        if (df == 0) {
            if (target != EMPTY) return 0;
            if (dr == dir) {
                if (((to >> 3) == promo_rank) != (promo != NONE)) return 0;
            } else if (dr == 2 * dir) {
                if (promo != NONE || (from >> 3) != (pos.side == WHITE ? 1 : 6) ||
                    pos.board[from + 8 * dir] != EMPTY) return 0;
                flags |= DOUBLE_PUSH;
            } else return 0;
        } else if (std::abs(df) == 1 && dr == dir) {
            if (target == EMPTY) {
                if (to != pos.ep) return 0;
                flags |= CAPTURE | EP;
            }
            if (((to >> 3) == promo_rank) != (promo != NONE)) return 0;
        } else return 0;
    } else if (pt == KING && std::abs((to & 7) - (from & 7)) == 2) {
        const int home = pos.side == WHITE ? 4 : 60;
        if (from != home || (to >> 3) != (from >> 3) || target != EMPTY) return 0;
        const int available = (pos.rights >> (2 * pos.side)) & 3;
        const Side them = opposite(pos.side);
        if (to > from) {
            if (!(available & 1) || pos.board[home + 1] != EMPTY || pos.board[home + 2] != EMPTY ||
                pos.board[home + 3] != piece_of(pos.side, ROOK) ||
                pos.attacked(home, them) || pos.attacked(home + 1, them)) return 0;
        } else {
            if (!(available & 2) || pos.board[home - 1] != EMPTY || pos.board[home - 2] != EMPTY ||
                pos.board[home - 3] != EMPTY || pos.board[home - 4] != piece_of(pos.side, ROOK) ||
                pos.attacked(home, them) || pos.attacked(home - 1, them)) return 0;
        }
        flags |= CASTLE;
    } else {
        const uint64_t occ = pos.occ[WHITE] | pos.occ[BLACK];
        uint64_t reach = 0;
        if (pt == KNIGHT) reach = knight_attack_mask(from);
        else if (pt == BISHOP) reach = bishop_attacks(from, occ);
        else if (pt == ROOK) reach = rook_attacks(from, occ);
        else if (pt == QUEEN) reach = rook_attacks(from, occ) | bishop_attacks(from, occ);
        else if (pt == KING) reach = king_attack_mask(from);
        if (!(reach & (uint64_t(1) << to))) return 0;
    }
    return encode_move(from, to, promo, flags);
}

struct TTEntry {
    Move move = 0;
    int score = 0;
    int eval = EVAL_NONE;
    int depth = -1;
    Bound bound = VACANT;
    bool tt_pv = false;
};

int pack_mate(int score, int ply) {
    if (score >= MATE_BOUND) return score + ply;
    if (score <= -MATE_BOUND) return score - ply;
    return score;
}

int unpack_mate(int score, int ply) {
    if (score >= MATE_BOUND) return score - ply;
    if (score <= -MATE_BOUND) return score + ply;
    return score;
}

// Every worker searches the whole tree. The shared table is what splits the
// work: a position stored by one thread becomes a cutoff for the others.
struct WorkerResult {
    Move move = 0;
    int depth = 0, score = 0, seldepth = 0;
    std::array<Move, MAX_PLY> pv{};
    int length = 0;
};

struct Team {
    std::atomic<uint64_t> nodes{0};
    std::atomic<bool> done{false};
    std::array<WorkerResult, 16> results{};
    Move fallback = 0;

    uint64_t reserve_batch(uint64_t limit, uint64_t batch) {
        auto count = nodes.load(std::memory_order_relaxed);
        while (count < limit) {
            const uint64_t take = std::min(batch, limit - count);
            if (nodes.compare_exchange_weak(count, count + take, std::memory_order_relaxed))
                return take;
        }
        return 0;
    }

    const WorkerResult& select(int workers) const {
        const auto& leader = results[0];
        const WorkerResult* winner = &leader;
        int deepest = leader.depth;
        int min_score = leader.score;
        for (int i = 1; i < workers; ++i) {
            if (!results[i].move || !results[i].depth) continue;
            deepest = std::max(deepest, results[i].depth);
            if (results[i].score > -MATE_BOUND) min_score = std::min(min_score, results[i].score);
        }
        std::int64_t best_support = -1;
        for (int i = 0; i < workers; ++i) {
            const auto& candidate = results[i];
            if (!candidate.move || !candidate.depth || candidate.depth + 2 < deepest) continue;
            if (candidate.score >= MATE_BOUND &&
                (winner->score < MATE_BOUND || winner->score < candidate.score)) {
                winner = &candidate;
                continue;
            }
            if (winner->score >= MATE_BOUND ||
                (candidate.score <= -MATE_BOUND && leader.score > -MATE_BOUND)) continue;
            std::int64_t support = (candidate.move == leader.move) ? 20 : 0;
            for (int j = 0; j < workers; ++j) {
                const auto& member = results[j];
                if (member.move == candidate.move && member.depth + 2 >= deepest)
                    support += std::int64_t(std::max(1, member.score - min_score + 10)) *
                               std::int64_t(member.depth + 3 - deepest);
            }
            if (support > best_support ||
                (support == best_support && candidate.depth > winner->depth)) {
                best_support = support;
                winner = &candidate;
            }
        }
        return *winner;
    }
};

struct Table {
    struct Entry {
        std::atomic<uint64_t> key_xor{0};
        std::atomic<uint64_t> payload{0};
    };
    struct alignas(64) Bucket {
        std::array<Entry, 4> entries{};
    };
    static_assert(sizeof(Entry) == 16);
    static_assert(sizeof(Bucket) == 64);

    static uint64_t pack_payload(std::uint16_t m16, bool tt_pv, std::int16_t score,
                                 std::int16_t eval, std::uint8_t depth, Bound bound, std::uint8_t age6) {
        const uint64_t w0 = uint64_t(m16 & 0x7FFFU) | (uint64_t(tt_pv) << 15);
        const uint64_t w1 = uint64_t(std::uint16_t(score)) << 16;
        const uint64_t w2 = uint64_t(std::uint16_t(eval)) << 32;
        const uint64_t d = uint64_t(depth) << 48;
        const uint64_t gb = uint64_t((std::uint8_t(bound) & 3U) | ((age6 & 63U) << 2)) << 56;
        return w0 | w1 | w2 | d | gb;
    }

    static std::uint16_t payload_move16(uint64_t pl) { return std::uint16_t(pl & 0x7FFFU); }
    static bool payload_pv(uint64_t pl) { return ((pl >> 15) & 1U) != 0; }
    static std::int16_t payload_score(uint64_t pl) { return std::int16_t(std::uint16_t((pl >> 16) & 0xFFFFU)); }
    static std::int16_t payload_eval(uint64_t pl) { return std::int16_t(std::uint16_t((pl >> 32) & 0xFFFFU)); }
    static std::uint8_t payload_depth(uint64_t pl) { return std::uint8_t((pl >> 48) & 0xFFU); }
    static Bound payload_bound(uint64_t pl) { return Bound((pl >> 56) & 3U); }
    static std::uint8_t payload_age(uint64_t pl) { return std::uint8_t((pl >> 58) & 63U); }

    std::unique_ptr<Bucket[]> buckets;
    std::size_t bucket_count = 0;
    std::uint8_t age = 0;

    void resize(std::size_t mb) {
        bucket_count = std::max<std::size_t>(1, mb) * 1024 * 1024 / sizeof(Bucket);
        buckets = std::make_unique<Bucket[]>(bucket_count);
    }

    void clear() {
        for (std::size_t i = 0; i < bucket_count; ++i) {
            for (auto& e : buckets[i].entries) {
                e.key_xor.store(0, std::memory_order_relaxed);
                e.payload.store(0, std::memory_order_relaxed);
            }
        }
    }

    std::size_t index_of(uint64_t key) const {
        return (uint64_t(std::uint32_t(key)) * bucket_count) >> 32;
    }

    void prefetch(uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&buckets[index_of(key)], 0, 1);
#endif
    }

    bool probe(const Position& pos, uint64_t tt_key, Move& preferred, TTEntry& out) const {
        const auto index = index_of(tt_key);
        const auto& entries = buckets[index].entries;
        for (const Entry& e : entries) {
            const uint64_t pl = e.payload.load(std::memory_order_relaxed);
            const uint64_t kx = e.key_xor.load(std::memory_order_relaxed);
            const Bound bound = payload_bound(pl);
            if (bound == VACANT || (kx ^ pl) != tt_key) continue;
            out.move = unpack_tt_move(pos, payload_move16(pl));
            preferred = out.move;
            out.score = int(payload_score(pl));
            out.eval = int(payload_eval(pl));
            out.depth = int(payload_depth(pl));
            out.bound = bound;
            out.tt_pv = payload_pv(pl);
            return true;
        }
        return false;
    }

    void store(uint64_t tt_key, int depth, int ply, int score, int raw_eval,
               Bound bound, Move move, bool tt_pv) {
        const auto index = index_of(tt_key);
        auto& entries = buckets[index].entries;
        const std::uint8_t cur_age = std::uint8_t(age & 63U);
        Entry* target = &entries[0];
        int worst = 100000;
        std::uint16_t m16 = move ? pack_tt_move(move) : 0;
        std::int16_t stored_eval = std::int16_t(raw_eval);
        bool stored_pv = tt_pv;

        for (Entry& e : entries) {
            const uint64_t pl = e.payload.load(std::memory_order_relaxed);
            const uint64_t kx = e.key_xor.load(std::memory_order_relaxed);
            const Bound eb = payload_bound(pl);
            if (eb == VACANT) {
                target = &e;
                break;
            }
            const std::uint8_t ed = payload_depth(pl);
            const std::uint8_t ea = payload_age(pl);
            if ((kx ^ pl) == tt_key) {
                if ((!depth && ed) ||
                    (int(ed) > depth + 3 && bound != EXACT && ea == cur_age)) {
                    if (m16 && !payload_move16(pl)) {
                        const uint64_t patched = (pl & ~0x7FFFULL) | uint64_t(m16);
                        e.key_xor.store(tt_key ^ patched, std::memory_order_relaxed);
                        e.payload.store(patched, std::memory_order_relaxed);
                    }
                    return;
                }
                if (!m16) m16 = payload_move16(pl);
                if (stored_eval == EVAL_NONE) stored_eval = payload_eval(pl);
                stored_pv = stored_pv || payload_pv(pl);
                target = &e;
                break;
            }
            const int rel_age = int((cur_age - ea) & 63U);
            const int quality = int(ed) + 2 * (eb == EXACT) + 2 * int(payload_pv(pl)) - 8 * rel_age;
            if (quality < worst) {
                target = &e;
                worst = quality;
            }
        }
        const uint64_t new_pl = pack_payload(m16, stored_pv, std::int16_t(pack_mate(score, ply)),
                                             stored_eval, std::uint8_t(std::clamp(depth, 0, 255)),
                                             bound, cur_age);
        target->key_xor.store(tt_key ^ new_pl, std::memory_order_relaxed);
        target->payload.store(new_pl, std::memory_order_relaxed);
    }

    int fullness() const {
        int used = 0;
        const auto n = std::min<std::size_t>(250, bucket_count);
        const std::uint8_t cur_age = std::uint8_t(age & 63U);
        for (std::size_t i = 0; i < n; ++i) {
            for (const auto& e : buckets[i].entries) {
                const uint64_t pl = e.payload.load(std::memory_order_relaxed);
                used += payload_bound(pl) != VACANT && payload_age(pl) == cur_age;
            }
        }
        return int(used * 1000 / (4 * n));
    }
};

struct ThreatMasks {
    uint64_t t[7]{};
    int pair(int pt, int from, int to) const {
        const uint64_t mask = t[pt];
        return (int((mask & (uint64_t(1) << from)) != 0) << 1) |
               int((mask & (uint64_t(1) << to)) != 0);
    }
};

static ThreatMasks compute_threats(const Position& p) {
    constexpr uint64_t a_file = 0x0101010101010101ULL, h_file = a_file << 7;
    const Side them = opposite(p.side);
    const uint64_t occ = p.occ[WHITE] | p.occ[BLACK];
    const uint64_t epawns = p.bb[piece_of(them, PAWN)];
    const uint64_t tpawn = them == WHITE
        ? ((epawns & ~a_file) << 7) | ((epawns & ~h_file) << 9)
        : ((epawns & ~a_file) >> 9) | ((epawns & ~h_file) >> 7);
    uint64_t tminor = tpawn;
    uint64_t knights = p.bb[piece_of(them, KNIGHT)];
    while (knights) tminor |= knight_attack_mask(pop_lsb(knights));
    uint64_t bishops = p.bb[piece_of(them, BISHOP)];
    while (bishops) tminor |= bishop_attacks(pop_lsb(bishops), occ);
    uint64_t trook = tminor;
    uint64_t rooks = p.bb[piece_of(them, ROOK)];
    while (rooks) trook |= rook_attacks(pop_lsb(rooks), occ);
    uint64_t tall = trook | king_attack_mask(p.king[them]);
    uint64_t queens = p.bb[piece_of(them, QUEEN)];
    while (queens) {
        const int sq = pop_lsb(queens);
        tall |= bishop_attacks(sq, occ) | rook_attacks(sq, occ);
    }
    ThreatMasks m{};
    m.t[PAWN] = tall;
    m.t[KNIGHT] = m.t[BISHOP] = tpawn;
    m.t[ROOK] = tminor;
    m.t[QUEEN] = trook;
    m.t[KING] = tall;
    return m;
}

struct LazyThreats {
    ThreatMasks m{};
    bool ready = false;
    const ThreatMasks& get(const Position& p) {
        if (!ready) {
            m = compute_threats(p);
            ready = true;
        }
        return m;
    }
};

struct Heuristics {
    std::int16_t history[2][64][64]{};
    std::int16_t threat_hist[2][4][12][64]{};
    Move counter[2][64][64]{};
    std::array<std::array<std::int16_t, 768>, 768> cont{};
    std::array<std::array<std::int16_t, 768>, 768> cap_cont{};
    std::int16_t pawn_hist[512][12][64]{};
    std::int16_t capture_hist[2][7][64][7]{};
    std::int16_t pawn_correction[2][16384]{};
    std::int16_t nonpawn_correction[2][2][16384]{};
    std::int16_t minor_correction[2][16384]{};
    std::int16_t major_correction[2][16384]{};
    std::int16_t cont_corr[2][16384]{};

    static int cont_index(Piece pc, int sq) {
        return (int(pc) - 1) * 64 + sq;
    }

    static int pawn_hist_index(const Position& p) {
        const uint64_t ph = p.bb[WP] * 0xc6a4a7935bd1e995ULL ^
                            p.bb[BP] * 0x9e3779b97f4a7c15ULL;
        return int(ph >> 55);
    }

    static std::size_t cont_corr_index(int c1, int c2) {
        const uint64_t h = uint64_t(c1) * 0x9e3779b97f4a7c15ULL ^
                           uint64_t(c2 >= 0 ? c2 : 768) * 0xd6e8feb86659fd93ULL;
        return std::size_t(h >> 50);
    }

    void clear() {
        std::memset(this, 0, sizeof(*this));
    }

    std::array<std::int16_t*, 5> correction_slots(const Position& p) {
        const uint64_t pawns = p.bb[WP] * 0xc6a4a7935bd1e995ULL ^
                               p.bb[BP] * 0x9e3779b97f4a7c15ULL;
        const uint64_t minors = p.bb[WN] * 0xbf58476d1ce4e5b9ULL ^
                                p.bb[WB] * 0x94d049bb133111ebULL ^
                                p.bb[BN] * 0xe7037ed1a0b428dbULL ^
                                p.bb[BB] * 0xa0761d6478bd642fULL ^
                                uint64_t(p.king[WHITE] | (p.king[BLACK] << 6)) * 0x9e3779b97f4a7c15ULL;
        const uint64_t majors = p.bb[WR] * 0xd6e8feb86659fd93ULL ^
                                p.bb[WQ] * 0xa5a3564e27f8862dULL ^
                                p.bb[BR] * 0x8ebc6af09c88c6e3ULL ^
                                p.bb[BQ] * 0x589965cc75374cc3ULL ^
                                uint64_t(p.king[WHITE] | (p.king[BLACK] << 6)) * 0x9e3779b97f4a7c15ULL;
        std::array<std::int16_t*, 5> slots{
            &pawn_correction[p.side][pawns >> 50],
            nullptr,
            nullptr,
            &minor_correction[p.side][minors >> 50],
            &major_correction[p.side][majors >> 50],
        };
        for (const Side side : {WHITE, BLACK}) {
            const uint64_t pieces = p.bb[piece_of(side, KNIGHT)] * 0xe7037ed1a0b428dbULL ^
                                    p.bb[piece_of(side, BISHOP)] * 0xa0761d6478bd642fULL ^
                                    p.bb[piece_of(side, ROOK)] * 0x8ebc6af09c88c6e3ULL ^
                                    p.bb[piece_of(side, QUEEN)] * 0x589965cc75374cc3ULL ^
                                    uint64_t(p.king[side]) * 0x9e3779b97f4a7c15ULL;
            slots[1 + side] = &nonpawn_correction[p.side][side][pieces >> 50];
        }
        return slots;
    }

    int correction(const Position& p, int scale, int c1, int c2) {
        const auto slots = correction_slots(p);
        int sum = 2 * *slots[0] + *slots[1] + *slots[2] + *slots[3] + *slots[4];
        if (c1 >= 0) {
            sum += cont_corr[p.side][cont_corr_index(c1, c2)];
            return sum / (7 * scale);
        }
        return sum / (6 * scale);
    }

    void update_correction(const Position& p, int depth, int error, int c1 = -1, int c2 = -1) {
        constexpr int limit = 128 * 140;
        const int bonus = std::clamp(error, -160, 160) * std::min(depth + 1, 14);
        for (auto* slot : correction_slots(p))
            *slot = std::int16_t(*slot + bonus - *slot * std::abs(bonus) / limit);
        if (c1 >= 0) {
            auto& cc = cont_corr[p.side][cont_corr_index(c1, c2)];
            cc = std::int16_t(cc + bonus - cc * std::abs(bonus) / limit);
        }
    }

    void decay() {
        for (auto& side : history)
            for (auto& from : side)
                for (auto& value : from) value = std::int16_t(value * 3 / 4);
        for (auto& side : threat_hist)
            for (auto& tp : side)
                for (auto& pc : tp)
                    for (auto& value : pc) value = std::int16_t(value * 3 / 4);
        for (auto& ph : pawn_hist)
            for (auto& pc : ph)
                for (auto& value : pc) value = std::int16_t(value * 3 / 4);
        for (auto& side : capture_hist)
            for (auto& piece : side)
                for (auto& to : piece)
                    for (auto& value : to) value = std::int16_t(value * 3 / 4);
        for (auto& row : cap_cont)
            for (auto& value : row) value = std::int16_t(value * 3 / 4);
    }

    void reward_capture(int side, int attacker, int to, int victim, int bonus) {
        auto& slot = capture_hist[side][attacker][to][victim];
        slot = std::int16_t(slot + bonus - slot * std::abs(bonus) / HISTORY_LIMIT);
    }

    int cap_cont_score(int c1, int c2, Piece pc, int to) const {
        const int cur = cont_index(pc, to);
        int sc = 0;
        if (c1 >= 0) sc += cap_cont[c1][cur];
        if (c2 >= 0) sc += cap_cont[c2][cur];
        return sc;
    }

    void reward_cap_cont_at(int cur, int bonus, int c1, int c2) {
        auto update = [&](int ci, int b) {
            if (ci < 0 || b == 0) return;
            auto& slot = cap_cont[ci][cur];
            slot = std::int16_t(slot + b - slot * std::abs(b) / HISTORY_LIMIT);
        };
        update(c1, bonus);
        update(c2, bonus);
    }

    int quiet_score(const Position& p, Move m, const ThreatMasks& threats,
                    int c1, int c2, int c4, int c6 = -1) const {
        const int from = from_sq(m), to = to_sq(m);
        const Piece pc = p.board[from];
        const int tp = threats.pair(type_of(pc), from, to);
        // Both slots are full-scale history. Average them so quiet ordering
        // stays on one table's magnitude.
        int sc = (history[p.side][from][to] + threat_hist[p.side][tp][int(pc) - 1][to]) / 2;
        sc += pawn_hist[pawn_hist_index(p)][int(pc) - 1][to];
        const int cur = cont_index(pc, to);
        if (c1 >= 0) sc += cont[c1][cur];
        if (c2 >= 0) sc += cont[c2][cur];
        if (c4 >= 0) sc += cont[c4][cur] / 2;
        if (c6 >= 0) sc += cont[c6][cur] / 2;
        return sc;
    }

    void reward_cont(Piece pc, int to, int bonus, int c1, int c2, int c4, int c6) {
        const int cur = cont_index(pc, to);
        auto update_cont = [&](int ci, int b) {
            if (ci < 0) return;
            auto& slot = cont[ci][cur];
            slot = std::int16_t(slot + b - slot * std::abs(b) / HISTORY_LIMIT);
        };
        update_cont(c1, bonus);
        update_cont(c2, bonus);
        update_cont(c4, bonus / 2);
        update_cont(c6, bonus / 2);
    }

    void reward(const Position& p, Move m, int bonus, const ThreatMasks& threats,
                int c1, int c2, int c4, int c6 = -1) {
        const int from = from_sq(m), to = to_sq(m);
        const Piece pc = p.board[from];
        const int tp = threats.pair(type_of(pc), from, to);
        auto& value = history[p.side][from][to];
        value = std::int16_t(value + bonus - value * std::abs(bonus) / HISTORY_LIMIT);
        auto& th = threat_hist[p.side][tp][int(pc) - 1][to];
        th = std::int16_t(th + bonus - th * std::abs(bonus) / HISTORY_LIMIT);
        auto& ph_slot = pawn_hist[pawn_hist_index(p)][int(pc) - 1][to];
        ph_slot = std::int16_t(ph_slot + bonus - ph_slot * std::abs(bonus) / HISTORY_LIMIT);
        reward_cont(pc, to, bonus, c1, c2, c4, c6);
    }
};

struct HistoryEntry {
    uint64_t key, trail;
    int floor;
    int visits;
    int previous;
    bool repeated;
    bool hypothetical;
};

struct Frame {
    Move killers[2]{};
    Move line[MAX_PLY]{};
    int length = 0;
    int static_value = -INF;
    int cont_slot = -1;
    int double_extensions = 0;
};

struct RootMove {
    Move move;
    int score = -INF;
    uint64_t nodes = 0;
    int ordering = -INF;
};

template<bool runtime_tuning>
struct Session {
    static constexpr const TuningParams& tuning() {
        if constexpr (runtime_tuning) return active_tuning;
        return default_tuning;
    }

    template<int limit>
    static int lmr_correction(int complexity) {
        if constexpr (runtime_tuning)
            return std::min(limit, complexity * limit / tuning().lmr_corr_div);
        return std::min(limit, complexity * (limit / default_tuning.lmr_corr_div));
    }

    Table& table;
    Heuristics& order;
    Position pos;
    const Limits& limits;
    std::atomic<bool>& stop;
    const Emitter& emit;
    const Clock::time_point started;
    std::vector<HistoryEntry> path;
    std::vector<RootMove> roots;
    std::array<Frame, MAX_PLY> stack;
    nnue_v2::EvaluatorContext& nnue_ctx;
    Team* team = nullptr;
    uint64_t nodes = 0;
    uint64_t node_budget = 0;
    uint64_t published_nodes = 0;
    uint64_t repetition_events = 0;
    uint64_t history_draws = 0;
    // In-search two-fold draws. Counted separately so an exact 0 proved only
    // by a path repetition is not written into the TT.
    uint64_t path_reps = 0;
    int root_index = 0;
    int iteration = 1, seldepth = 0, thread_id = 0;
    bool aborted = false;
    bool leader = true;
    const bool use_nnue_v2;
    Move partial_best = 0;
    int partial_score = -INF;
    std::array<Move, MAX_PLY> partial_line{};
    int partial_len = 0;
    unsigned clock_mask = 127;

    Session(Table& t, Heuristics& h, nnue_v2::EvaluatorContext& ctx, Position p,
            const std::vector<uint64_t>& history, const Limits& l, std::atomic<bool>& stopped,
            const Emitter& sink, Clock::time_point search_started, Team* group = nullptr, int id = 0)
        : table(t), order(h), pos(std::move(p)), limits(l), stop(stopped), emit(sink),
          started(search_started), nnue_ctx(ctx), team(group), thread_id(id), leader(id == 0),
          use_nnue_v2(nnue_v2::available()) {
        // The window starts after the last irreversible move. A bare FEN can
        // supply a halfmove clock without supplying the preceding positions.
        const bool includes_root = !history.empty() && history.back() == pos.key;
        const std::size_t ancestors = history.size() - (includes_root ? 1 : 0);
        const auto known = std::min<std::size_t>(pos.halfmove, ancestors);
        uint64_t trail = uint64_t(pos.halfmove - known) * 0x9e3779b97f4a7c15ULL;
        path.reserve(known + MAX_PLY + 1);
        for (auto i = ancestors - known; i < ancestors; ++i) {
            append_history(history[i], trail, 0);
            trail += history[i] + 0x9e3779b97f4a7c15ULL;
        }
        append_history(pos.key, trail, 0);
        root_index = int(path.size()) - 1;
        if (limits.hard_ms >= 0 && limits.hard_ms <= 100) clock_mask = 15;
    }

    void append_history(uint64_t key, uint64_t trail, int floor) {
        const int size = int(path.size());
        int visits = 1;
        int previous = -1;
        for (int i = size - 2; i >= floor; i -= 2) {
            if (path[i].key == key) {
                visits = path[i].visits + 1;
                previous = i;
                break;
            }
        }
        const bool repeated = visits > 1 || (size > floor && path.back().repeated);
        const bool hypothetical = size > floor && path.back().hypothetical;
        path.push_back({key, trail, floor, visits, previous, repeated, hypothetical});
    }

    void push(bool null_move = false) {
        const auto& prev = path.back();
        const auto floor = int(path.size());
        if (null_move) {
            path.push_back({pos.key, 0xd1b54a32d192ed03ULL + uint64_t(pos.halfmove), floor, 1, -1, prev.repeated, true});
        } else if (pos.halfmove == 0) {
            path.push_back({pos.key, 0, floor, 1, -1, false, false});
        } else {
            append_history(pos.key, prev.trail + prev.key + 0x9e3779b97f4a7c15ULL, prev.floor);
        }
    }

    uint64_t make_tt_key(int pieces) const {
        uint64_t k = pos.key;
        if (path.back().repeated) k ^= 0x9b0f8d4e12a7c351ULL;
        if (pos.halfmove >= 88 || (pieces == 3 && pos.halfmove >= 50))
            k ^= uint64_t(pos.halfmove) * 0x9e3779b97f4a7c15ULL;
        return k;
    }

    std::int64_t elapsed() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
    }

    void publish() {
        if (!team || limits.nodes) return;
        const uint64_t pending = nodes - published_nodes;
        if (!pending) return;
        team->nodes.fetch_add(pending, std::memory_order_relaxed);
        published_nodes = nodes;
    }

    bool interrupted(bool check_clock) {
        if (stop.load(std::memory_order_relaxed) ||
            (team && team->done.load(std::memory_order_relaxed)))
            aborted = true;
        else if (!team && limits.nodes && nodes >= limits.nodes)
            aborted = true;
        else if (check_clock && limits.hard_ms >= 0 && elapsed() >= limits.hard_ms)
            aborted = true;
        return aborted;
    }

    bool visit(int ply) {
        stack[ply].length = 0;
        if (interrupted((nodes & clock_mask) == 0)) return false;
        if (team && limits.nodes) {
            if (node_budget == 0) {
                node_budget = team->reserve_batch(limits.nodes, 64);
                if (!node_budget) {
                    aborted = true;
                    return false;
                }
            }
            --node_budget;
        }
        ++nodes;
        if (team && !limits.nodes && (nodes & 1023) == 0) publish();
        if (path.back().visits > 1) ++repetition_events;
        seldepth = std::max(seldepth, ply);
        return true;
    }

    bool draw() {
        const auto& current = path.back();
        // Checkmate takes precedence over a claimable fifty-move draw. Defer
        // the clock draw in check so search/qsearch can test for legal moves.
        if ((pos.halfmove >= 100 && !pos.in_check()) || pos.insufficient()) return true;
        // A second visit inside this search is a draw for the path, same as a
        // third visit of a position from the game. Neither score is stored:
        // the draw depends on the path, and an exact 0 in the TT makes the
        // next root return in a millisecond.
        if (current.previous > root_index) {
            ++path_reps;
            return true;
        }
        if (current.visits >= 3) {
            ++history_draws;
            ++path_reps;
            return true;
        }
        return false;
    }

    bool keep_tt(uint64_t entry_hdraws, uint64_t entry_reps, int score) const {
        if (history_draws != entry_hdraws) return false;
        if (score == 0 && path_reps != entry_reps) return false;
        return true;
    }

    int eval_from(int pieces, int tt_eval, int& raw_eval, int acc_ply = 0, int c1 = -1, int c2 = -1) {
        if (pieces == 3) {
            raw_eval = evaluate(pos);
            return raw_eval;
        }
        if (tt_eval != EVAL_NONE) raw_eval = tt_eval;
        else if (use_nnue_v2) raw_eval = nnue_v2::evaluate(nnue_ctx, acc_ply, pos, pieces);
        else raw_eval = evaluate(pos);
        int eval = raw_eval;
        if (pieces >= 4)
            eval += order.correction(pos, tuning().corr_scale, c1, c2);
        if (pos.halfmove > 0) {
            // Full (200 - halfmove) / 200 shrinkage is for queenless or thin
            // endings. A queen middlegame only moves a quarter of the way
            // toward zero, so a live queen position is not scored as a draw
            // just because the fifty-move clock has started.
            const int clock = std::min(pos.halfmove, 200);
            const uint64_t queens = pos.bb[piece_of(WHITE, QUEEN)] | pos.bb[piece_of(BLACK, QUEEN)];
            const uint64_t non_pawns =
                pos.bb[piece_of(WHITE, KNIGHT)] | pos.bb[piece_of(BLACK, KNIGHT)] |
                pos.bb[piece_of(WHITE, BISHOP)] | pos.bb[piece_of(BLACK, BISHOP)] |
                pos.bb[piece_of(WHITE, ROOK)] | pos.bb[piece_of(BLACK, ROOK)] | queens;
            const int npm = popcount(non_pawns);
            const int numer = (!queens || npm <= 3) ? (200 - clock) : (200 - clock / 4);
            eval = eval * numer / 200;
        }
        return eval;
    }

    int static_eval(int acc_ply = 0) {
        const int pieces = popcount(pos.occ[WHITE] | pos.occ[BLACK]);
        int raw = 0;
        return eval_from(pieces, EVAL_NONE, raw, acc_ply);
    }

    bool has_legal() {
        MoveList list;
        if (pos.in_check()) pos.generate_evasions(list);
        else pos.generate(list);
        Undo u;
        for (int i = 0; i < list.count; ++i) {
            if (!pos.make(list.moves[i], u)) continue;
            pos.unmake(list.moves[i], u);
            return true;
        }
        return false;
    }

    // A pawn that never leaves the king's file, or starts off all possible
    // pin rays, can advance without exposing the king. Caller is out of check.
    bool has_quiet_pawn_push() const {
        const uint64_t occupied = pos.occ[WHITE] | pos.occ[BLACK];
        const uint64_t free_ahead = pos.side == WHITE ? ~(occupied >> 8) : ~(occupied << 8);
        return (free_ahead & pos.bb[piece_of(pos.side, PAWN)] &
                king_geometry.safe_pawn_push[pos.king[pos.side]]) != 0;
    }

    bool has_move_when_not_in_check(Move tt_move = 0) {
        // A stored move that still unpacks was legal here, so this is not stalemate.
        if (tt_move && unpack_tt_move(pos, pack_tt_move(tt_move)) == tt_move)
            return true;
        if (has_quiet_pawn_push()) return true;
        // In a check-free position the king's starting square cannot mask a
        // slider attack on an adjacent destination: it would itself be in check.
        uint64_t steps = king_geometry.adjacent[pos.king[pos.side]] & ~pos.occ[pos.side];
        while (steps)
            if (!pos.attacked(pop_lsb(steps), opposite(pos.side))) return true;
        return has_legal();
    }

    void pv(int ply, Move m) {
        auto& here = stack[ply];
        const auto& child = stack[ply + 1];
        here.line[0] = m;
        std::copy_n(child.line, child.length, here.line + 1);
        here.length = child.length + 1;
    }

    enum Stage : std::uint8_t {
        STAGE_TT,
        STAGE_GEN_CAPTURES,
        STAGE_GOOD_CAPTURES,
        STAGE_KILLER_1,
        STAGE_KILLER_2,
        STAGE_COUNTER,
        STAGE_GEN_QUIETS,
        STAGE_QUIETS,
        STAGE_BAD_CAPTURES,
        STAGE_DONE
    };

    struct MovePicker {
        const Session& s;
        const Position& pos;
        LazyThreats& threats;
        Move tt_move;
        Move killer1;
        Move killer2;
        Move counter;
        Move excluded;
        int c1, c2, c4, c6;
        int see_threshold;
        bool tactical_only;
        bool in_check;
        bool evasions_ready = false;
        bool skip_quiets = false;
        Stage stage = STAGE_TT;

        Move caps[128]{};
        int cap_scores[128]{};
        int cap_idx = 0, cap_count = 0;

        Move bad_caps[128]{};
        int bad_idx = 0, bad_count = 0;

        Move quiets[256]{};
        int quiet_scores[256]{};
        int quiet_idx = 0, quiet_count = 0;

        MovePicker(const Session& sess, int ply, LazyThreats& tm, Move tt, Move prev, Move excl,
                   bool tact_only, int see_thresh, bool check_node)
            : s(sess), pos(sess.pos), threats(tm), tt_move(tt),
              killer1(tact_only ? 0 : sess.stack[ply].killers[0]),
              killer2(tact_only ? 0 : sess.stack[ply].killers[1]),
              counter((tact_only || !prev) ? 0 : sess.order.counter[pos.side][from_sq(prev)][to_sq(prev)]),
              excluded(excl),
              c1((tact_only || ply < 1) ? -1 : sess.stack[ply].cont_slot),
              c2((tact_only || ply < 2) ? -1 : sess.stack[ply - 1].cont_slot),
              c4((tact_only || ply < 4) ? -1 : sess.stack[ply - 3].cont_slot),
              c6((tact_only || ply < 6) ? -1 : sess.stack[ply - 5].cont_slot),
              see_threshold(see_thresh),
              tactical_only(tact_only),
              in_check(check_node) {}

        static bool valid_quiet(const Position& p, Move m) {
            return m && quiet(m) && unpack_tt_move(p, pack_tt_move(m)) == m;
        }

        Move next(int& priority_out) {
            switch (stage) {
                case STAGE_TT:
                    stage = STAGE_GEN_CAPTURES;
                    if (tt_move && tt_move != excluded && (!tactical_only || !quiet(tt_move))) {
                        priority_out = 1000000;
                        return tt_move;
                    }
                    [[fallthrough]];
                case STAGE_GEN_CAPTURES: {
                    if (in_check) {
                        MoveList list;
                        pos.generate_evasions(list);
                        for (int i = 0; i < list.count; ++i) {
                            const Move m = list.moves[i];
                            if (m == tt_move || m == excluded) continue;
                            if (!quiet(m)) {
                                const int victim = (m & EP) ? PAWN : type_of(pos.board[to_sq(m)]);
                                const int attacker = type_of(pos.board[from_sq(m)]);
                                const int gain = MATERIAL[victim] + MATERIAL[promotion(m)];
                                int sc = gain * 6 - MATERIAL[attacker] / 8;
                                if (victim) {
                                    sc += s.order.capture_hist[pos.side][attacker][to_sq(m)][victim] / 2;
                                    sc += s.order.cap_cont_score(c1, c2, pos.board[from_sq(m)], to_sq(m)) / 2;
                                }
                                caps[cap_count] = m;
                                cap_scores[cap_count] = sc;
                                ++cap_count;
                            } else if (!tactical_only) {
                                quiets[quiet_count++] = m;
                            }
                        }
                        evasions_ready = true;
                    } else {
                        MoveList list;
                        pos.generate(list, true);
                        for (int i = 0; i < list.count; ++i) {
                            const Move m = list.moves[i];
                            if (m == tt_move || m == excluded) continue;
                            const int victim = (m & EP) ? PAWN : type_of(pos.board[to_sq(m)]);
                            const int attacker = type_of(pos.board[from_sq(m)]);
                            const int gain = MATERIAL[victim] + MATERIAL[promotion(m)];
                            int sc = gain * 6 - MATERIAL[attacker] / 8;
                            if (victim) {
                                sc += s.order.capture_hist[pos.side][attacker][to_sq(m)][victim] / 2;
                                sc += s.order.cap_cont_score(c1, c2, pos.board[from_sq(m)], to_sq(m)) / 2;
                            }
                            caps[cap_count] = m;
                            cap_scores[cap_count] = sc;
                            ++cap_count;
                        }
                    }
                    stage = STAGE_GOOD_CAPTURES;
                    [[fallthrough]];
                }
                case STAGE_GOOD_CAPTURES:
                    while (cap_idx < cap_count) {
                        int best = cap_idx;
                        for (int j = cap_idx + 1; j < cap_count; ++j)
                            if (cap_scores[j] > cap_scores[best]) best = j;
                        std::swap(caps[cap_idx], caps[best]);
                        std::swap(cap_scores[cap_idx], cap_scores[best]);
                        const Move m = caps[cap_idx];
                        const int sc = cap_scores[cap_idx];
                        ++cap_idx;
                        if (tactical_only) {
                            priority_out = 200000 + sc;
                            return m;
                        }
                        const int victim = (m & EP) ? PAWN : type_of(pos.board[to_sq(m)]);
                        const int attacker = type_of(pos.board[from_sq(m)]);
                        const int cap_h = victim ? s.order.capture_hist[pos.side][attacker][to_sq(m)][victim] : 0;
                        const int dyn_see = std::clamp(-cap_h / s.tuning().caphist_see_div, -120, 30);
                        if (see_ge(pos, m, dyn_see)) {
                            priority_out = 200000 + sc;
                            return m;
                        }
                        bad_caps[bad_count++] = m;
                    }
                    if (tactical_only) {
                        stage = STAGE_DONE;
                        return 0;
                    }
                    stage = STAGE_KILLER_1;
                    [[fallthrough]];
                case STAGE_KILLER_1:
                    stage = STAGE_KILLER_2;
                    if (!skip_quiets && killer1 != tt_move && killer1 != excluded &&
                        valid_quiet(pos, killer1)) {
                        priority_out = s.order.quiet_score(pos, killer1, threats.get(pos), c1, c2, c4, c6);
                        return killer1;
                    }
                    [[fallthrough]];
                case STAGE_KILLER_2:
                    stage = STAGE_COUNTER;
                    if (!skip_quiets && killer2 != tt_move && killer2 != excluded &&
                        killer2 != killer1 && valid_quiet(pos, killer2)) {
                        priority_out = s.order.quiet_score(pos, killer2, threats.get(pos), c1, c2, c4, c6);
                        return killer2;
                    }
                    [[fallthrough]];
                case STAGE_COUNTER:
                    stage = STAGE_GEN_QUIETS;
                    if (!skip_quiets && counter != tt_move && counter != excluded &&
                        counter != killer1 && counter != killer2 && valid_quiet(pos, counter)) {
                        priority_out = s.order.quiet_score(pos, counter, threats.get(pos), c1, c2, c4, c6);
                        return counter;
                    }
                    [[fallthrough]];
                case STAGE_GEN_QUIETS:
                    stage = STAGE_QUIETS;
                    if (!skip_quiets) {
                        if (evasions_ready) {
                            int kept = 0;
                            if (quiet_count > 0) {
                                const ThreatMasks& tm = threats.get(pos);
                                for (int i = 0; i < quiet_count; ++i) {
                                    const Move m = quiets[i];
                                    if (m == killer1 || m == killer2 || m == counter) continue;
                                    quiets[kept] = m;
                                    quiet_scores[kept] = s.order.quiet_score(pos, m, tm, c1, c2, c4, c6);
                                    ++kept;
                                }
                            }
                            quiet_count = kept;
                        } else {
                            MoveList list;
                            pos.generate_quiets(list);
                            if (list.count > 0) {
                                const ThreatMasks& tm = threats.get(pos);
                                for (int i = 0; i < list.count; ++i) {
                                    const Move m = list.moves[i];
                                    if (m == tt_move || m == excluded || m == killer1 ||
                                        m == killer2 || m == counter) continue;
                                    quiets[quiet_count] = m;
                                    quiet_scores[quiet_count] = s.order.quiet_score(pos, m, tm, c1, c2, c4, c6);
                                    ++quiet_count;
                                }
                            }
                        }
                    }
                    [[fallthrough]];
                case STAGE_QUIETS:
                    if (!skip_quiets && quiet_idx < quiet_count) {
                        int best = quiet_idx;
                        for (int j = quiet_idx + 1; j < quiet_count; ++j)
                            if (quiet_scores[j] > quiet_scores[best]) best = j;
                        std::swap(quiets[quiet_idx], quiets[best]);
                        std::swap(quiet_scores[quiet_idx], quiet_scores[best]);
                        priority_out = quiet_scores[quiet_idx];
                        return quiets[quiet_idx++];
                    }
                    stage = STAGE_BAD_CAPTURES;
                    [[fallthrough]];
                case STAGE_BAD_CAPTURES:
                    if (bad_idx < bad_count) {
                        priority_out = -200000;
                        return bad_caps[bad_idx++];
                    }
                    stage = STAGE_DONE;
                    [[fallthrough]];
                case STAGE_DONE:
                    return 0;
            }
            return 0;
        }
    };

    void record_quiet_cutoff(int ply, Move m, Move previous, int depth, LazyThreats& threats,
                             const Move* failed_quiets, int failed_count) {
        Frame& f = stack[ply];
        if (f.killers[0] != m) { f.killers[1] = f.killers[0]; f.killers[0] = m; }
        if (previous) order.counter[pos.side][from_sq(previous)][to_sq(previous)] = m;
        const int bonus = std::max(24, std::min(tuning().hist_bonus_slope * depth - 100, tuning().hist_bonus_cap));
        const int malus = -std::clamp(tuning().hist_malus_slope * depth - 60, 20, 1800);
        const int c1 = ply >= 1 ? stack[ply].cont_slot : -1;
        const int c2 = ply >= 2 ? stack[ply - 1].cont_slot : -1;
        const int c4 = ply >= 4 ? stack[ply - 3].cont_slot : -1;
        const int c6 = ply >= 6 ? stack[ply - 5].cont_slot : -1;
        const ThreatMasks& tm = threats.get(pos);
        order.reward(pos, m, bonus, tm, c1, c2, c4, c6);
        for (int i = 0; i < failed_count; ++i)
            order.reward(pos, failed_quiets[i], malus, tm, c1, c2, c4, c6);
    }

    int qsearch(int alpha, int beta, int ply, bool check, int acc_ply = 0) {
        if (!visit(ply)) return 0;
        if (draw()) return check && !has_legal() ? -MATE + ply : 0;
        if (ply == MAX_PLY - 1)
            return has_legal() ? static_eval(acc_ply) : (check ? -MATE + ply : 0);

        const bool pv_node = beta - alpha > 1;
        const int original_alpha = alpha;
        const int pieces = popcount(pos.occ[WHITE] | pos.occ[BLACK]);
        const uint64_t ttk = make_tt_key(pieces);
        const uint64_t entry_hdraws = history_draws;
        const uint64_t entry_reps = path_reps;
        Move preferred = 0, best_move = 0;
        TTEntry tt;
        const bool tt_hit = table.probe(pos, ttk, preferred, tt);
        const bool tt_pv = pv_node || (tt_hit && tt.tt_pv);
        if (!pv_node && tt_hit) {
            const int score = unpack_mate(tt.score, ply);
            if (tt.bound == EXACT || (tt.bound == LOWER && score >= beta) ||
                (tt.bound == UPPER && score <= alpha)) {
                if (!check && !has_move_when_not_in_check(preferred)) return 0;
                return score;
            }
        }

        int raw_eval = EVAL_NONE;
        int best = -INF, stand_pat = -INF;
        const int c1_slot = ply >= 1 ? stack[ply].cont_slot : -1;
        const int c2_slot = ply >= 2 ? stack[ply - 1].cont_slot : -1;
        if (!check) {
            best = stand_pat = eval_from(pieces, tt_hit ? tt.eval : EVAL_NONE, raw_eval, acc_ply, c1_slot, c2_slot);
            if (tt_hit) {
                const int tt_sc = unpack_mate(tt.score, ply);
                if (std::abs(tt_sc) < TB_WIN - MAX_PLY &&
                    (tt.bound == EXACT || (tt.bound == LOWER && tt_sc > best) ||
                     (tt.bound == UPPER && tt_sc < best)))
                    best = stand_pat = tt_sc;
            }
            if (best >= beta) {
                if (!has_move_when_not_in_check(preferred)) return 0;
                if (keep_tt(entry_hdraws, entry_reps, best))
                    table.store(ttk, 0, ply, best, raw_eval, LOWER, 0, tt_pv);
                return best;
            }
            alpha = std::max(alpha, best);
        }

        LazyThreats threats;
        MovePicker picker(*this, ply, threats, preferred, 0, 0, !check, -30, check);
        int legal = 0, priority = 0;
        Move m = picker.next(priority);
        if (m) {
            CheckPinInfo ci;
            pos.set_check_squares(ci);
            bool have_blockers = false;
            do {
                if (!check && m != preferred) {
                    const PieceType promo = promotion(m);
                    if (promo == ROOK || promo == BISHOP) continue;
                    const int attacker = type_of(pos.board[from_sq(m)]);
                    const int dest = to_sq(m);
                    const bool gives_direct_check = (ci.check_sq[promo ? promo : attacker] & (uint64_t(1) << dest)) != 0;
                    if (!gives_direct_check && promo == NONE) {
                        const int victim = (m & EP) ? PAWN : type_of(pos.board[dest]);
                        if ((pieces > 5 && stand_pat + MATERIAL[victim] + tuning().qdelta_margin < alpha) ||
                            !see_ge(pos, m, -tuning().qsee_margin))
                            continue;
                    }
                }
                const int child_cont = Heuristics::cont_index(pos.board[from_sq(m)], to_sq(m));
                Undo u;
                if (!have_blockers) {
                    pos.set_check_blockers(ci, check);
                    have_blockers = true;
                }
                if (!pos.is_legal(m, ci.pinned, check)) continue;
                const bool child_check = pos.gives_check(m, ci);
                pos.make_unchecked(m, u);
                table.prefetch(pos.key);
                ++legal;
                stack[ply + 1].cont_slot = child_cont;
                stack[ply + 1].double_extensions = stack[ply].double_extensions;
                push();
                if (use_nnue_v2) nnue_v2::push_move(nnue_ctx, acc_ply + 1, pos, m, u);
                const int score = -qsearch(-beta, -alpha, ply + 1, child_check, acc_ply + 1);
                path.pop_back();
                pos.unmake(m, u);
                if (aborted) return 0;
                if (score > best) { best = score; best_move = m; }
                if (score <= alpha) continue;
                alpha = score;
                if (pv_node) pv(ply, m);
                if (alpha >= beta) break;
            } while ((m = picker.next(priority)));
        }
        if (legal == 0) {
            if (check) return -MATE + ply;
            if (!has_move_when_not_in_check(preferred)) return 0;
        }
        if (keep_tt(entry_hdraws, entry_reps, best)) {
            const auto bound = best >= beta ? LOWER : best <= original_alpha ? UPPER : EXACT;
            table.store(ttk, 0, ply, best, raw_eval, bound, best_move, tt_pv);
        }
        return best;
    }

    bool has_non_pawn_material(Side side) const {
        return (pos.bb[piece_of(side, KNIGHT)] | pos.bb[piece_of(side, BISHOP)] |
                pos.bb[piece_of(side, ROOK)] | pos.bb[piece_of(side, QUEEN)]) != 0;
    }

    int search(int depth, int alpha, int beta, int ply, Move previous, bool allow_null, bool check,
               bool cut_node = false, Move excluded = 0, int acc_ply = 0) {
        if (depth <= 0) return qsearch(alpha, beta, ply, check, acc_ply);
        if (!visit(ply)) return 0;
        if (draw()) return check && !has_legal() ? -MATE + ply : 0;
        if (ply == MAX_PLY - 1)
            return has_legal() ? static_eval(acc_ply) : (check ? -MATE + ply : 0);
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
        const bool singular_search = excluded != 0;
        if (!singular_search && check && (!cut_node || depth <= 7) && ply < 2 * iteration + 4) ++depth;
        const bool pv_node = beta - alpha > 1;
        const int original_alpha = alpha;
        const int pieces = popcount(pos.occ[WHITE] | pos.occ[BLACK]);
        const uint64_t ttk = make_tt_key(pieces);
        const uint64_t entry_hdraws = history_draws;
        const uint64_t entry_reps = path_reps;
        Move preferred = 0;
        TTEntry tt;
        const bool tt_hit = !singular_search && table.probe(pos, ttk, preferred, tt);
        const bool tt_pv = pv_node || (tt_hit && tt.tt_pv);
        const bool tt_capture = tt_hit && tt.move && !quiet(tt.move);
        int tt_score = 0, tt_depth = -1;
        Bound tt_bound = VACANT;
        if (tt_hit) {
            tt_score = unpack_mate(tt.score, ply);
            tt_depth = tt.depth;
            tt_bound = tt.bound;
        }
        const int c1_slot = ply >= 1 ? stack[ply].cont_slot : -1;
        const int c2_slot = ply >= 2 ? stack[ply - 1].cont_slot : -1;
        const int c4_slot = ply >= 4 ? stack[ply - 3].cont_slot : -1;
        const int c6_slot = ply >= 6 ? stack[ply - 5].cont_slot : -1;
        if (!singular_search && !pv_node && tt_hit && tt_depth >= depth) {
            if (tt_bound == EXACT || (tt_bound == LOWER && tt_score >= beta) ||
                (tt_bound == UPPER && tt_score <= alpha)) {
                if (!check && !has_move_when_not_in_check(preferred)) return 0;
                if (tt_score >= beta && tt.move && quiet(tt.move) && tt_depth >= 2) {
                    const int bonus = std::max(24, std::min(tuning().hist_bonus_slope * depth - 100, 1400));
                    const ThreatMasks tm = compute_threats(pos);
                    order.reward(pos, tt.move, bonus, tm, c1_slot, c2_slot, c4_slot, c6_slot);
                }
                return tt_score;
            }
        }
        if (!pv_node && !singular_search && ply > 0 && pieces <= syzygy::max_pieces() &&
            (depth >= syzygy::probe_depth() || pieces < syzygy::max_pieces())) {
            const syzygy::WdlResult tb = syzygy::probe_wdl(pos);
            if (tb != syzygy::WDL_NONE) {
                const int tb_score = tb == syzygy::WDL_WIN ? (TB_WIN - ply)
                                   : tb == syzygy::WDL_LOSS ? (-TB_WIN + ply) : 0;
                const Bound tb_bound = tb == syzygy::WDL_WIN ? LOWER
                                     : tb == syzygy::WDL_LOSS ? UPPER : EXACT;
                if (tb_bound == EXACT || (tb_bound == LOWER && tb_score >= beta) ||
                    (tb_bound == UPPER && tb_score <= alpha)) {
                    if (keep_tt(entry_hdraws, entry_reps, tb_score))
                        table.store(ttk, std::min(MAX_PLY - 1, depth + 4), ply, tb_score, EVAL_NONE, tb_bound, 0, tt_pv);
                    return tb_score;
                }
            }
        }

        auto& f = stack[ply];
        int raw_eval = EVAL_NONE;
        // The excluded-move search is this same position. The parent already
        // folded the TT static eval into the stack, and the probe above is
        // skipped so a cutoff cannot see the excluded move.
        const int static_eval_val = singular_search
            ? (check ? -INF : f.static_value)
            : (check ? -INF : eval_from(pieces, tt_hit ? tt.eval : EVAL_NONE, raw_eval, acc_ply, c1_slot, c2_slot));
        f.static_value = static_eval_val;
        int eval = static_eval_val;
        if (!check && tt_hit && std::abs(tt_score) < TB_WIN - MAX_PLY &&
            (tt_bound == EXACT || (tt_bound == LOWER && tt_score > eval) ||
             (tt_bound == UPPER && tt_score < eval))) {
            eval = tt_score;
        }
        bool improving = false;
        if (!check) {
            if (ply >= 2 && stack[ply - 2].static_value != -INF)
                improving = f.static_value > stack[ply - 2].static_value;
            else if (ply >= 4 && stack[ply - 4].static_value != -INF)
                improving = f.static_value > stack[ply - 4].static_value;
        }
        const int corrplexity = (!check && raw_eval != EVAL_NONE) ? std::abs(f.static_value - raw_eval) : 0;
        // No TT move: search one ply shallower. A cut node that already has a
        // move keeps its depth, so depth 6 still reaches the singular test.
        if (!singular_search && !check && depth >= 4 && !preferred)
            --depth;
        if (!singular_search && !pv_node && !check && std::abs(beta) < MATE_BOUND &&
            pos.halfmove < 94) {
            const int stand = eval;
            const int margin = tuning().rfp_margin * depth - tuning().rfp_improving * improving;
            if (depth <= tuning().rfp_max_depth && stand - margin >= beta)
                return !has_move_when_not_in_check(preferred) ? 0 : stand - margin;
            if (depth <= 2 && stand + tuning().razor_base + tuning().razor_quad * depth * depth < alpha) {
                const int tactical = qsearch(alpha - 1, alpha, ply, false, acc_ply);
                if (aborted || tactical < alpha) return tactical;
            }
            if (allow_null && has_non_pawn_material(pos.side) && depth >= 3 && stand >= beta &&
                has_move_when_not_in_check(preferred)) {
                const auto us = pos.side;
                const auto them = opposite(us);
                const bool has_major = (pos.bb[piece_of(us, ROOK)] | pos.bb[piece_of(us, QUEEN)]) != 0;
                const int minor_count = popcount(pos.bb[piece_of(us, KNIGHT)] | pos.bb[piece_of(us, BISHOP)]);
                const bool zugzwang_risk = !has_major && minor_count == 1;
                const bool major_material = has_major &&
                                            (pos.bb[piece_of(them, ROOK)] | pos.bb[piece_of(them, QUEEN)]);
                const bool confident = cut_node && major_material && pos.halfmove < 68 &&
                                       popcount(pos.bb[piece_of(us, PAWN)]) >= 2 &&
                                       pos.bb[piece_of(them, PAWN)] && eval >= beta + 60;
                const int reduction = tuning().nmp_base + depth / tuning().nmp_div +
                                      std::min(3, (stand - beta) / tuning().nmp_eval_div) + int(confident);
                Undo u;
                pos.make_null(u);
                stack[ply + 1].cont_slot = -1;
                stack[ply + 1].double_extensions = f.double_extensions;
                push(true);
                const int score = -search(depth - reduction - 1, -beta, 1 - beta,
                                          ply + 1, 0, false, false, !cut_node, 0, acc_ply);
                path.pop_back();
                pos.unmake_null(u);
                if (aborted) return 0;
                if (score >= beta) {
                    if ((depth < 12 && !(zugzwang_risk && depth >= 6)) ||
                        (confident && depth <= 16 && score >= beta + 60))
                        return score >= MATE_BOUND ? beta : score;
                    const int verified = search(depth - reduction, beta - 1, beta,
                                                ply, previous, false, check, cut_node, 0, acc_ply);
                    if (aborted) return 0;
                    if (verified >= beta) return std::min(score, verified);
                }
            }
        }

        LazyThreats threats;
        CheckPinInfo ci;
        bool have_ci = false;

        // Verify a promising tactical move at a higher threshold before
        // spending the full depth on a non-PV cutoff.
        if (!singular_search && !pv_node && !check && depth >= 5 &&
            std::abs(beta) < MATE_BOUND - 200) {
            const int margin = tuning().probcut_margin - improving * tuning().probcut_improving;
            const int target = beta + margin;
            if (!tt_hit || tt_depth < depth - 3 || tt_bound == LOWER || tt_score >= target) {
                MovePicker prob_picker(*this, ply, threats, preferred, previous, 0, true, 0, check);
                const int min_gain = std::max(0, target - eval);
                int trials = 0, dummy_prio = 0;
                while (trials < 2) {
                    const Move capture = prob_picker.next(dummy_prio);
                    if (!capture) break;
                    if (!see_ge(pos, capture, min_gain)) continue;
                    const int child_cont = Heuristics::cont_index(pos.board[from_sq(capture)], to_sq(capture));
                    Undo undo;
                    if (!have_ci) {
                        ci = pos.check_pin_info();
                        have_ci = true;
                    }
                    if (!pos.is_legal(capture, ci.pinned, false)) continue;
                    const bool child_check = pos.gives_check(capture, ci);
                    pos.make_unchecked(capture, undo);
                    table.prefetch(pos.key);
                    ++trials;
                    stack[ply + 1].cont_slot = child_cont;
                    stack[ply + 1].double_extensions = f.double_extensions;
                    push();
                    if (use_nnue_v2) nnue_v2::push_move(nnue_ctx, acc_ply + 1, pos, capture, undo);
                    int score = -qsearch(-target, 1 - target, ply + 1, child_check, acc_ply + 1);
                    if (!aborted && score >= target)
                        score = -search(depth - 4, -target, 1 - target, ply + 1,
                                        capture, true, child_check, false, 0, acc_ply + 1);
                    path.pop_back();
                    pos.unmake(capture, undo);
                    if (aborted) return 0;
                    if (score >= target && score < MATE_BOUND) {
                        if (keep_tt(entry_hdraws, entry_reps, score))
                            table.store(ttk, depth - 3, ply, score, raw_eval, LOWER, capture, tt_pv);
                        return score - margin;
                    }
                }
            }
        }

        // Singular extensions with double extensions, multi-cut, and negative extensions.
        int singular_extension = 0;
        if (ply > 0 && !singular_search && !check && depth >= 6 && tt_hit && tt.move &&
            tt_bound != UPPER && tt_depth + 3 >= depth && std::abs(tt_score) < TB_WIN - MAX_PLY &&
            ply < 2 * iteration) {
            const int sbeta = tt_score - 2 * depth;
            const int sdepth = (depth - 1) / 2;
            // Keep killers. The excluded move is already skipped, and clearing
            // them worsens ordering in the verification search.
            const int sscore = search(sdepth, sbeta - 1, sbeta,
                                      ply, previous, true, false, cut_node, tt.move, acc_ply);
            f.static_value = static_eval_val;
            if (aborted) return 0;
            if (sscore < sbeta) {
                preferred = tt.move;
                singular_extension = (!pv_node && sscore < sbeta - 25 && f.double_extensions <= 6) ? 2 : 1;
            } else if (sbeta >= beta) {
                return sbeta;
            } else if (tt_score >= beta) {
                singular_extension = -1;
            } else if (cut_node) {
                singular_extension = -2;
            }
        }

        const bool prune_quiets = !singular_search && !pv_node && !check && depth <= 8 &&
                                  std::abs(alpha) < MATE_BOUND && pos.halfmove < 94;
        if (!have_ci) ci = pos.check_pin_info(check);

        const auto& reductions = reduction_table<runtime_tuning>();
        MovePicker picker(*this, ply, threats, preferred, previous, excluded, false, -30, check);
        Move tried_quiets[64]{};
        int tried_quiet_count = 0;
        struct TriedCap { int attacker, dest, victim, cur; } tried_caps[32]{};
        int tried_cap_count = 0;

        Move best_move = 0;
        int best = -INF, legal = 0, priority = 0;
        while (const Move m = picker.next(priority)) {
            if (m == excluded) continue;
            const Side mover = pos.side;
            const Piece moved_pc = pos.board[from_sq(m)];
            const int attacker = type_of(moved_pc);
            const int dest = to_sq(m);
            const bool is_quiet = quiet(m);
            const PieceType promo = promotion(m);
            const bool gives_direct_check = (ci.check_sq[promo ? promo : attacker] & (uint64_t(1) << dest)) != 0;
            const bool advanced_pawn = attacker == PAWN &&
                                       (mover == WHITE ? (dest >> 3) >= 5 : (dest >> 3) <= 2);
            const bool promo_push = attacker == PAWN &&
                                    (mover == WHITE ? (dest >> 3) >= 6 : (dest >> 3) <= 1);

            if (legal > 0 && best > -MATE_BOUND && !singular_search && !pv_node && !check &&
                !gives_direct_check && !(m & CASTLE)) {
                const int lmr_est = std::max(0, depth - (reductions[std::min(depth, 63)][std::min(legal, 63)] >> 10));
                if (prune_quiets && is_quiet) {
                    if (depth <= 6 && priority < -tuning().hist_prune_mult * depth) continue;
                    if (!promo_push && priority < 8000) {
                        const int lmp_limit = (tuning().lmp_base + depth * depth) / (2 - int(improving));
                        if (legal >= lmp_limit) {
                            picker.skip_quiets = true;
                            continue;
                        }
                        if (lmr_est <= 6 && eval + tuning().futility_base + tuning().futility_step * lmr_est <= alpha)
                            continue;
                    }
                }
                if (depth <= 6 && promo == NONE) {
                    if (is_quiet && prune_quiets && priority < 8000 &&
                        !see_ge(pos, m, -tuning().see_quiet_quad * lmr_est * lmr_est))
                        continue;
                    const int cap_victim = (m & CAPTURE)
                        ? ((m & EP) ? PAWN : type_of(pos.board[dest]))
                        : 0;
                    const int cap_h = cap_victim ? order.capture_hist[mover][attacker][dest][cap_victim] : 0;
                    const int hist_shift = std::clamp(cap_h / tuning().caphist_see_div, -60 * depth, 15 * depth);
                    if ((m & CAPTURE) && !see_ge(pos, m, -tuning().see_cap_lin * depth - hist_shift))
                        continue;
                }
            }

            const int child_cont = Heuristics::cont_index(moved_pc, dest);
            const int extend = (m == preferred) ? singular_extension : 0;
            Undo u;
            if (!pos.is_legal(m, ci.pinned, check)) continue;
            const bool child_check = pos.gives_check(m, ci);
            pos.make_unchecked(m, u);
            table.prefetch(pos.key);
            ++legal;
            const int victim = (m & CAPTURE) ? int((m & EP) ? PAWN : type_of(u.captured)) : 0;
            stack[ply + 1].cont_slot = child_cont;
            stack[ply + 1].double_extensions = f.double_extensions + (extend >= 2);
            push();
            if (use_nnue_v2) nnue_v2::push_move(nnue_ctx, acc_ply + 1, pos, m, u);
            const int next_depth = std::max(0, depth - 1 + extend);
            int score;
            if (legal == 1) {
                score = -search(next_depth, -beta, -alpha, ply + 1, m, true, child_check,
                                !pv_node && !cut_node, 0, acc_ply + 1);
            } else {
                int r = 0;
                if (!singular_search && depth >= 2 && legal >= 2 + int(pv_node) && !extend) {
                    r = reductions[std::min(depth, 63)][std::min(legal, 63)];
                    if (is_quiet) {
                        if (!pv_node) r += tuning().lmr_nonpv;
                        if (tt_pv) r -= tuning().lmr_ttpv + 512 * int(pv_node);
                        if (!improving) r += tuning().lmr_not_impr;
                        if (cut_node) r += tuning().lmr_cut;
                        if (tt_capture) r += 512;
                        if (check || child_check) r -= 1024;
                        if (advanced_pawn) r -= 768;
                        r -= lmr_correction<1024>(corrplexity);
                        r -= std::clamp(priority * 1024 / tuning().lmr_hist_div, -2048, 2560);
                    } else if (!child_check && promo == NONE) {
                        const int base_r = (priority < 0) ? r : (r / 2);
                        r = base_r + 512 * int(!improving) + 768 * int(cut_node);
                        if (tt_pv) r -= tuning().lmr_ttpv;
                        r -= lmr_correction<512>(corrplexity);
                        const int cap_h = order.capture_hist[mover][attacker][dest][victim];
                        r -= std::clamp(cap_h * 1024 / 8192, -1024, 1024);
                    } else {
                        r = 0;
                    }
                    if (thread_id && r > 0 && ((legal + thread_id) & 3) == 0) r += 512;
                    // SEE ranks a capture of the checker like Qxg5 as a queen blunder, so
                    // the move is deferred to the bad-capture stage (priority < 0) and
                    // given the full reduction. The quiet follow-up that wins the queen
                    // back then falls over the horizon. Search that capture at full
                    // depth. Do not clamp the minimax score to SEE.
                    if (check && (m & CAPTURE) && priority < 0) r = 0;
                }
                const int red = (r > 0 && next_depth > 1)
                    ? std::clamp((r + 512) >> 10, 0, next_depth - 1)
                    : 0;
                const int lmr_depth = next_depth - red;
                score = -search(lmr_depth, -alpha - 1, -alpha, ply + 1, m, true, child_check, true, 0, acc_ply + 1);
                if (!aborted && red && score > alpha) {
                    const bool do_deeper = !pv_node && score > best + 40 + 2 * lmr_depth;
                    const bool do_shallower = score < best + lmr_depth;
                    const int re_depth = std::max(1, next_depth + int(do_deeper) - int(do_shallower));
                    score = -search(re_depth, -alpha - 1, -alpha, ply + 1, m, true, child_check, !cut_node, 0, acc_ply + 1);
                    if (!aborted && (score <= alpha || score >= beta)) {
                        const int cb = score >= beta ? std::max(24, std::min(tuning().hist_bonus_slope * next_depth - 100, 1400))
                                                     : -std::clamp(tuning().hist_malus_slope * next_depth - 60, 20, 1200);
                        if (is_quiet)
                            order.reward_cont(moved_pc, dest, cb, c1_slot, c2_slot, c4_slot, c6_slot);
                        else if (victim)
                            order.reward_cap_cont_at(child_cont, cb, c1_slot, c2_slot);
                    }
                }
                if (!aborted && pv_node && score > alpha)
                    score = -search(next_depth, -beta, -alpha, ply + 1, m, true, child_check, false, 0, acc_ply + 1);
            }
            path.pop_back();
            pos.unmake(m, u);
            if (aborted) return 0;
            if (score > best) { best = score; best_move = m; }
            if (score <= alpha) {
                if (!singular_search) {
                    if (is_quiet && tried_quiet_count < 64) tried_quiets[tried_quiet_count++] = m;
                    else if (victim && tried_cap_count < 32)
                        tried_caps[tried_cap_count++] = {attacker, dest, victim, child_cont};
                }
                continue;
            }
            alpha = score;
            if (pv_node) pv(ply, m);
            if (alpha >= beta) {
                if (!singular_search) {
                    const int cap_bonus = std::max(24, std::min(tuning().hist_bonus_slope * depth - 100, tuning().hist_bonus_cap));
                    const int cap_malus = -std::clamp(tuning().hist_malus_slope * depth - 60, 20, 1800);
                    if (is_quiet) record_quiet_cutoff(ply, m, previous, depth, threats, tried_quiets, tried_quiet_count);
                    else if (victim) {
                        order.reward_capture(mover, attacker, dest, victim, cap_bonus);
                        order.reward_cap_cont_at(child_cont, cap_bonus, c1_slot, c2_slot);
                    }
                    for (int k = 0; k < tried_cap_count; ++k) {
                        order.reward_capture(mover, tried_caps[k].attacker, tried_caps[k].dest,
                                             tried_caps[k].victim, cap_malus);
                        order.reward_cap_cont_at(tried_caps[k].cur, cap_malus, c1_slot, c2_slot);
                    }
                }
                break;
            }
            if (!singular_search) {
                if (is_quiet && tried_quiet_count < 64) tried_quiets[tried_quiet_count++] = m;
                else if (victim && tried_cap_count < 32)
                    tried_caps[tried_cap_count++] = {attacker, dest, victim, child_cont};
            }
        }
        if (!legal) return singular_search ? alpha : (check ? -MATE + ply : 0);
        if (singular_search) return best;
        const auto bound = best >= beta ? LOWER : best <= original_alpha ? UPPER : EXACT;
        if (keep_tt(entry_hdraws, entry_reps, best))
            table.store(ttk, depth, ply, best, raw_eval, bound, best_move, tt_pv);
        if (!check && pieces >= 4 && std::abs(best) < TB_WIN - MAX_PLY &&
            (bound == UPPER || (best_move && quiet(best_move))) &&
            (bound != LOWER || best > f.static_value) &&
            (bound != UPPER || best < f.static_value)) {
            order.update_correction(pos, depth, best - f.static_value, c1_slot, c2_slot);
        }
        return best;
    }

    int root_search(int depth, int alpha, int beta) {
        if (!visit(0)) return 0;
        const bool root_in_check = pos.in_check();
        int best = -INF;
        for (std::size_t i = 0; i < roots.size(); ++i) {
            auto& r = roots[i];
            const uint64_t started_nodes = nodes;
            const int child_cont = Heuristics::cont_index(pos.board[from_sq(r.move)], to_sq(r.move));
            Undo u;
            pos.make(r.move, u); // roots were validated once before the first iteration
            table.prefetch(pos.key);
            stack[1].cont_slot = child_cont;
            stack[1].double_extensions = 0;
            push();
            if (use_nnue_v2) nnue_v2::push_move(nnue_ctx, 1, pos, r.move, u);
            const bool child_check = pos.in_check();
            int score;
            if (i == 0) {
                score = -search(depth - 1, -beta, -alpha, 1, r.move, true, child_check, false, 0, 1);
            } else {
                const int rank = to_sq(r.move) >> 3;
                const bool advanced_pawn = type_of(pos.board[to_sq(r.move)]) == PAWN &&
                                           (pos.side == BLACK ? rank >= 5 : rank <= 2);
                const int reduce = (!root_in_check && i >= 5 && depth >= 4 && quiet(r.move) &&
                                    !child_check && !advanced_pawn)
                                   ? (1 + int(i >= 12 && depth >= 8)) : 0;
                score = -search(std::max(0, depth - 1 - reduce), -alpha - 1, -alpha, 1, r.move, true, child_check, true, 0, 1);
                if (!aborted && reduce && score > alpha)
                    score = -search(depth - 1, -alpha - 1, -alpha, 1, r.move, true, child_check, true, 0, 1);
                if (!aborted && score > alpha)
                    score = -search(depth - 1, -beta, -alpha, 1, r.move, true, child_check, false, 0, 1);
            }
            path.pop_back();
            pos.unmake(r.move, u);
            if (aborted) return 0;
            r.score = score;
            r.nodes += nodes - started_nodes;
            if (score > best) { best = score; pv(0, r.move); }
            if (score > alpha) {
                partial_best = r.move;
                partial_score = score;
                partial_len = stack[0].length;
                std::copy_n(stack[0].line, partial_len, partial_line.begin());
            }
            alpha = std::max(alpha, score);
            if (alpha >= beta) break;
        }
        return best;
    }

    void info(int depth, int score, int pv_index = 0, int pv_count = 1) {
        if (team && pv_index == 0 && depth > 0 && stack[0].length) {
            auto& result = team->results[thread_id];
            result = {stack[0].line[0], depth, score, seldepth, {}, stack[0].length};
            std::copy_n(stack[0].line, result.length, result.pv.begin());
        }
        if (!leader) return;
        publish();
        const auto ms = elapsed();
        const uint64_t shown = team ? team->nodes.load(std::memory_order_relaxed) : nodes;
        std::ostringstream s;
        s << "info depth " << depth << " seldepth " << seldepth;
        if (pv_count > 1) s << " multipv " << (pv_index + 1);
        s << " score ";
        if (score >= MATE_BOUND) s << "mate " << (MATE - score + 1) / 2;
        else if (score <= -MATE_BOUND) s << "mate " << -(MATE + score) / 2;
        else s << "cp " << score;
        s << " nodes " << shown << " nps " << shown * 1000 / std::max<std::int64_t>(1, ms)
          << " hashfull " << table.fullness() << " time " << ms;
        if (stack[0].length) {
            s << " pv";
            for (int i = 0; i < stack[0].length; ++i) s << ' ' << move_text(stack[0].line[i]);
        }
        emit(s.str());
    }

    void finish(Move best) {
        if (!leader) return;
        const bool wait = limits.infinite && !limits.depth && !limits.nodes && limits.hard_ms < 0;
        if (team && !wait) team->done.store(true, std::memory_order_relaxed);
        if (wait)
            while (!stop.load(std::memory_order_relaxed))
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
        if (team) {
            team->done.store(true, std::memory_order_relaxed);
            team->fallback = best;
        } else {
            emit("bestmove " + (best ? move_text(best) : std::string("0000")));
        }
    }

    void run_multipv(Move best) {
        const int lines = std::min(limits.multipv, std::min(int(roots.size()), 8));
        const int maximum = limits.depth > 0 ? std::min(limits.depth, MAX_PLY - 3) : MAX_PLY - 3;
        std::array<Move, 8> used{};
        for (iteration = 1; iteration <= maximum; ++iteration) {
            int first_score = 0;
            for (int line = 0; line < lines; ++line) {
                int best_score = -INF;
                Move best_move = 0;
                std::array<Move, MAX_PLY> saved{};
                int saved_len = 0;
                for (std::size_t i = 0; i < roots.size(); ++i) {
                    const Move m = roots[i].move;
                    bool skip = false;
                    for (int earlier = 0; earlier < line; ++earlier)
                        skip = skip || used[earlier] == m;
                    if (skip) continue;
                    Undo u;
                    pos.make(m, u);
                    push();
                    if (use_nnue_v2) nnue_v2::push_move(nnue_ctx, 1, pos, m, u);
                    const bool child_check = pos.in_check();
                    const int score = -search(iteration - 1, -INF, INF, 1, m, true, child_check, false, 0, 1);
                    path.pop_back();
                    pos.unmake(m, u);
                    if (aborted) break;
                    roots[i].score = score;
                    if (score > best_score) {
                        best_score = score;
                        best_move = m;
                        saved[0] = m;
                        const int child = std::min(stack[1].length, MAX_PLY - 1);
                        std::copy_n(stack[1].line, child, saved.begin() + 1);
                        saved_len = child + 1;
                    }
                }
                if (aborted || !best_move) break;
                used[line] = best_move;
                std::copy_n(saved.begin(), saved_len, stack[0].line);
                stack[0].length = saved_len;
                if (line == 0) {
                    best = best_move;
                    first_score = best_score;
                    partial_best = best_move;
                }
                info(iteration, best_score, line, lines);
            }
            if (aborted) {
                if (partial_best) best = partial_best;
                break;
            }
            std::stable_sort(roots.begin(), roots.end(), [](const RootMove& a, const RootMove& b) {
                return a.score > b.score;
            });
            if (limits.soft_ms >= 0 && elapsed() >= limits.soft_ms) break;
            if (interrupted(true)) break;
            if (!limits.infinite && std::abs(first_score) >= MATE_BOUND &&
                MATE - std::abs(first_score) <= iteration)
                break;
        }
        finish(best);
    }

    void run() {
        MoveList list;
        pos.generate(list);
        if (use_nnue_v2) nnue_v2::reset_root(nnue_ctx, pos);
        stack[0].static_value = pos.in_check() ? -INF : static_eval(0);
        Move preferred = 0;
        TTEntry cached;
        table.probe(pos, make_tt_key(popcount(pos.occ[WHITE] | pos.occ[BLACK])), preferred, cached);
        for (int i = 0; i < list.count; ++i) {
            Move m = list.moves[i];
            if (!limits.root_moves.empty() && std::find(limits.root_moves.begin(),
                limits.root_moves.end(), m) == limits.root_moves.end()) continue;
            Undo u;
            if (!pos.make(m, u)) continue;
            if (use_nnue_v2) nnue_v2::push_move(nnue_ctx, 1, pos, m, u);
            const int priority = m == preferred ? INF : -static_eval(1);
            pos.unmake(m, u);
            roots.push_back({m, priority});
        }
        if (roots.empty()) {
            if (leader) {
                info(0, pos.in_check() && !has_legal() ? -MATE : 0);
                finish(0);
            }
            return;
        }
        std::stable_sort(roots.begin(), roots.end(), [](const RootMove& a, const RootMove& b) {
            return a.score > b.score;
        });
        Move best = roots.front().move;
        if (draw()) {
            if (leader) {
                stack[0].line[0] = best;
                stack[0].length = 1;
                info(0, 0);
                finish(best);
            }
            return;
        }
        if (leader && !limits.depth && !limits.nodes && !limits.infinite &&
            limits.multipv == 1 && limits.root_moves.empty()) {
            int tb_wdl = 0;
            const Move tb_move = syzygy::probe_root_best(pos, tb_wdl);
            if (tb_move) {
                const int tb_sc = tb_wdl > 0 ? TB_WIN : (tb_wdl < 0 ? -TB_WIN : 0);
                stack[0].line[0] = tb_move;
                stack[0].length = 1;
                info(1, tb_sc);
                finish(tb_move);
                return;
            }
        }
        if (!limits.infinite && limits.multipv == 1 && limits.root_moves.empty() &&
            popcount(pos.occ[WHITE] | pos.occ[BLACK]) <= syzygy::max_pieces()) {
            std::vector<Move> candidates;
            candidates.reserve(roots.size());
            for (const auto& rm : roots) candidates.push_back(rm.move);
            int tb_wdl = 0;
            if (syzygy::filter_root_wdl(pos, candidates, tb_wdl)) {
                roots.erase(std::remove_if(roots.begin(), roots.end(), [&](const RootMove& rm) {
                    return std::find(candidates.begin(), candidates.end(), rm.move) == candidates.end();
                }), roots.end());
                best = roots.front().move;
            }
        }
        if (leader && limits.multipv > 1) {
            run_multipv(best);
            return;
        }
        int previous_score = 0;
        std::array<int, 3> score_hist{};
        int score_hist_count = 0;
        Move previous_best = 0;
        int stable_depths = 0;
        stack[0].cont_slot = -1;
        stack[0].double_extensions = 0;
        const int maximum = limits.depth > 0 ? std::min(limits.depth, MAX_PLY - 3) : MAX_PLY - 3;
        for (iteration = 1; iteration <= maximum; ++iteration) {
            partial_best = 0;
            partial_score = -INF;
            partial_len = 0;
            const uint64_t started_nodes = nodes;
            for (auto& root : roots) root.nodes = 0;
            int window = iteration >= 5 ? tuning().asp_window : INF;
            int alpha = std::max(-INF, previous_score - window);
            int beta = std::min(INF, previous_score + window);
            int asp_depth = iteration;
            int score = 0;
            for (;;) {
                score = root_search(asp_depth, alpha, beta);
                if (aborted) break;
                if (score > alpha && score < beta) break;
                window = window > 1000 ? INF : window + window / 2 + 4;
                if (score <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-INF, score - window);
                    asp_depth = iteration;
                } else {
                    const Move fh_move = stack[0].length > 0 ? stack[0].line[0] : partial_best;
                    if (fh_move) {
                        auto it = std::find_if(roots.begin(), roots.end(),
                                               [fh_move](const RootMove& rm) { return rm.move == fh_move; });
                        if (it != roots.end() && it != roots.begin())
                            std::rotate(roots.begin(), it, it + 1);
                    }
                    beta = std::min(INF, score + window);
                    if (iteration >= 6 && std::abs(score) < MATE_BOUND)
                        asp_depth = std::max(std::max(1, iteration - 1), asp_depth - 1);
                }
            }
            if (aborted) {
                if (asp_depth == iteration && partial_best && partial_best != best) {
                    best = partial_best;
                    if (partial_len > 0 && partial_line[0] == best) {
                        std::copy_n(partial_line.begin(), partial_len, stack[0].line);
                        stack[0].length = partial_len;
                        info(iteration, partial_score);
                    }
                }
                break;
            }
            best = stack[0].line[0];
            stable_depths = best == previous_best ? std::min(stable_depths + 1, 5) : 0;
            info(iteration, score);
            for (auto& root : roots) {
                root.ordering = root.score;
                if (iteration >= 3 && std::abs(root.score) < MATE_BOUND - 200)
                    root.ordering += int(10 * std::log2(1.0 + root.nodes));
            }
            std::stable_sort(roots.begin(), roots.end(), [best](const RootMove& a, const RootMove& b) {
                if ((a.move == best) != (b.move == best)) return a.move == best;
                return a.ordering > b.ordering;
            });
            bool other_nonzero = false;
            for (const auto& rm : roots) {
                if (rm.move == best) continue;
                if (rm.score != 0 && std::abs(rm.score) < MATE_BOUND) other_nonzero = true;
            }
            // Exact 0 at depth 5 is how the stuck-draw lines were published
            // with seconds left. Keep searching while the iteration is still
            // shallow, or while another root move has a non-draw score.
            // A single legal move with a non-zero score still stops at depth 5.
            const bool hold_zero = score == 0 && (iteration < 10 || other_nonzero);
            if (roots.size() == 1 && limits.adaptive_time && !hold_zero && iteration >= 5)
                break;
            if (leader && limits.soft_ms >= 0) {
                auto target = limits.soft_ms;
                if (limits.adaptive_time && iteration >= 3 && std::abs(score) < MATE_BOUND) {
                    const int share = int(100 * roots.front().nodes / std::max<uint64_t>(1, nodes - started_nodes));
                    int avg_prev = previous_score;
                    if (score_hist_count > 0) {
                        const int n = std::min(3, score_hist_count);
                        int sum = 0;
                        for (int k = 0; k < n; ++k) sum += score_hist[k];
                        avg_prev = sum / n;
                    }
                    const int falling = std::clamp((avg_prev - score) * tuning().tm_falling_mul / 4, 0, 50);
                    const int stable_term = iteration >= 12 ? tuning().tm_stable_step * stable_depths : 0;
                    const int factor = std::clamp(148 - share / tuning().tm_share_div - stable_term + falling, 45, 185);
                    target = std::clamp(target * factor / 100, std::int64_t(1), limits.hard_ms);
                }
                if (elapsed() >= target && !hold_zero) break;
            }
            previous_best = best;
            previous_score = score;
            score_hist[score_hist_count % 3] = score;
            ++score_hist_count;
            if (interrupted(true)) break;
            if (!limits.infinite && std::abs(score) >= MATE_BOUND && MATE - std::abs(score) <= iteration)
                break;
        }
        finish(best);
    }
};

struct Worker {
    Table& table;
    std::unique_ptr<Heuristics> heuristics = std::make_unique<Heuristics>();
    std::unique_ptr<nnue_v2::EvaluatorContext> ctx = std::make_unique<nnue_v2::EvaluatorContext>();
    std::mutex mtx;
    std::condition_variable cv;
    bool busy = false;
    bool exit_flag = false;
    Position pos{};
    const std::vector<uint64_t>* history = nullptr;
    const Limits* limits = nullptr;
    std::atomic<bool>* stop = nullptr;
    const Emitter* emit = nullptr;
    Clock::time_point started{};
    Team* team = nullptr;
    int id = 1;
    std::thread thr;

    Worker(Table& t, int worker_id) : table(t), id(worker_id) {
        thr = std::thread([this] { loop(); });
    }
    ~Worker() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            exit_flag = true;
        }
        cv.notify_one();
        if (thr.joinable()) thr.join();
    }
    void start(const Position& p, const std::vector<uint64_t>* h, const Limits* l,
               std::atomic<bool>* s, const Emitter* e, Clock::time_point st, Team* tm) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            pos = p;
            history = h;
            limits = l;
            stop = s;
            emit = e;
            started = st;
            team = tm;
            busy = true;
        }
        cv.notify_one();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [this] { return !busy; });
    }
    void loop() {
        std::unique_lock<std::mutex> lk(mtx);
        for (;;) {
            cv.wait(lk, [this] { return busy || exit_flag; });
            if (exit_flag && !busy) break;
            lk.unlock();
            const auto run = [&](auto tuned) {
                auto session = std::make_unique<Session<decltype(tuned)::value>>(
                    table, *heuristics, *ctx, pos, *history, *limits, *stop, *emit, started, team, id);
                session->run();
                session->publish();
            };
            if (tuning_active) run(std::true_type{});
            else run(std::false_type{});
            lk.lock();
            busy = false;
            cv.notify_all();
        }
    }
};

} // namespace

struct Searcher::Impl {
    Table table;
    std::unique_ptr<Heuristics> heuristics = std::make_unique<Heuristics>();
    std::unique_ptr<nnue_v2::EvaluatorContext> leader_ctx = std::make_unique<nnue_v2::EvaluatorContext>();
    std::vector<std::unique_ptr<Worker>> pool;
    int threads = 1;
};

struct JoinWorkers {
    Team& team;
    std::vector<std::unique_ptr<Worker>>& pool;
    int active = 0;
    void join() {
        team.done.store(true, std::memory_order_relaxed);
        for (int i = 0; i < active; ++i) pool[std::size_t(i)]->wait();
    }
    ~JoinWorkers() { join(); }
};

Searcher::Searcher() : impl_(std::make_unique<Impl>()) { resize_hash(32); }
Searcher::~Searcher() = default;

void Searcher::resize_hash(std::size_t mb) { impl_->table.resize(mb); }

void Searcher::set_threads(int count) {
    impl_->threads = std::clamp(count, 1, 16);
    const int need = impl_->threads - 1;
    while (int(impl_->pool.size()) < need) {
        const int wid = int(impl_->pool.size()) + 1;
        impl_->pool.push_back(std::make_unique<Worker>(impl_->table, wid));
    }
    while (int(impl_->pool.size()) > need) impl_->pool.pop_back();
}

void Searcher::clear() {
    impl_->table.clear();
    impl_->heuristics->clear();
    for (auto& w : impl_->pool) w->heuristics->clear();
}

void Searcher::run(Position pos, const std::vector<uint64_t>& history,
                   const Limits& limits, std::atomic<bool>& stop, const Emitter& emit) {
    const auto started = limits.started == Clock::time_point{} ? Clock::now() : limits.started;
    ++impl_->table.age;
    impl_->heuristics->decay();
    for (auto& w : impl_->pool) w->heuristics->decay();
    const int workers = limits.multipv > 1 ? 0 : std::max(0, impl_->threads - 1);
    Team team;
    JoinWorkers join{team, impl_->pool, workers};
    for (int i = 0; i < workers; ++i)
        impl_->pool[std::size_t(i)]->start(pos, &history, &limits, &stop, &emit, started, &team);
    const auto run = [&](auto tuned) {
        auto session = std::make_unique<Session<decltype(tuned)::value>>(impl_->table, *impl_->heuristics, *impl_->leader_ctx,
                                                 pos, history, limits, stop, emit, started, workers ? &team : nullptr, 0);
        session->run();
        if (!workers) return;
        session->publish();
        join.join();
        const auto& result = team.select(workers + 1);
        if (result.move && result.move != team.fallback && &result != &team.results[0]) {
            std::copy_n(result.pv.begin(), result.length, session->stack[0].line);
            session->stack[0].length = result.length;
            session->seldepth = result.seldepth;
            session->info(result.depth, result.score);
            emit("bestmove " + move_text(result.move));
        } else {
            emit("bestmove " + (team.fallback ? move_text(team.fallback) : std::string("0000")));
        }
    };
    if (tuning_active) run(std::true_type{});
    else run(std::false_type{});
}

} // namespace aster
