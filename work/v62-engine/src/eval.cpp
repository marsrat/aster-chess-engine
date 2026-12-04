#include "chess.hpp"
#include "bucket_eval.hpp"
#include "nnue_v2.hpp"
#include "eval_sample.hpp"
#include "kpk.hpp"
#include "major_endgames.hpp"
#include "neural_eval.hpp"

#include <algorithm>
#include <cstdlib>
#include <type_traits>

namespace aster {
namespace {

using Bits = uint64_t;
constexpr Bits file_a = 0x0101010101010101ULL;
constexpr Bits dark_squares = 0xaa55aa55aa55aa55ULL;
constexpr int phase_weight[] = {0, 0, 1, 1, 2, 4, 0};
constexpr int exchange_value[] = {0, 100, 325, 340, 510, 960, 30000};
constexpr Bits bit(int s) { return 1ULL << s; }
constexpr int rank_of(int s) { return s >> 3; }
constexpr int file_of(int s) { return s & 7; }
constexpr int relative_rank(Side c, int s) { return rank_of(s) ^ (7 * int(c)); }
int distance(int a, int b) {
    return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b)));
}

struct Score {
    int mg = 0, eg = 0;
    void add(int middle, int end) { mg += middle; eg += end; }
};

constexpr Score material[] = {
    {0, 0}, {100, 124}, {327, 313}, {340, 343}, {502, 530}, {960, 944}, {0, 0}
};

struct Tables {
    Bits pawn[2][64]{}, knight[64]{}, king[64]{};
    Bits forward[2][64]{}, passed[2][64]{}, adjacent[8]{}, support[2][64]{};
    Score square[7][64]{};

    Tables() {
        for (int f = 0; f < 8; ++f) {
            if (f) adjacent[f] |= file_a << (f - 1);
            if (f < 7) adjacent[f] |= file_a << (f + 1);
        }
        for (int s = 0; s < 64; ++s) {
            const int f = file_of(s), r = rank_of(s);
            for (int t = 0; t < 64; ++t) {
                const int dx = file_of(t) - f, dy = rank_of(t) - r;
                if (distance(s, t) == 1) king[s] |= bit(t);
                if (std::abs(dx * dy) == 2) knight[s] |= bit(t);
                for (Side c : {WHITE, BLACK}) {
                    const int advance = c == WHITE ? dy : -dy;
                    if (std::abs(dx) == 1 && advance == 1) pawn[c][s] |= bit(t);
                    if (!dx && advance > 0) forward[c][s] |= bit(t);
                    if (std::abs(dx) <= 1 && advance > 0) passed[c][s] |= bit(t);
                    if (std::abs(dx) == 1 && advance <= 0) support[c][s] |= bit(t);
                }
            }

            const int file_offset = std::abs(2 * f - 7);
            const int center = 8 - (file_offset + std::abs(2 * r - 7)) / 2;
            const int home_corner = (r == 0 && (f <= 1 || f >= 6));
            const int pawn_center = std::max(0, 4 - file_offset);
            square[PAWN][s] = {pawn_center * std::min(r, 4) * 2 + (r == 3 ? 5 : 0),
                               r * 2 + (7 - file_offset) / 2};
            square[KNIGHT][s] = {8 * center - 35 - 13 * (r == 0) - 9 * home_corner,
                                 6 * center - 26};
            square[BISHOP][s] = {4 * center - 14 - 9 * (r == 0), 4 * center - 14};
            square[ROOK][s] = {2 * center - 7 + (r == 6 ? 12 : 0), 2 * center - 6 + r};
            square[QUEEN][s] = {2 * center - 7 - std::max(r - 2, 0) * 2, 4 * center - 15};
            const int castle_file = f == 1 || f == 2 || f == 6;
            square[KING][s] = {18 * castle_file * (r <= 1) - 9 * std::min(r, 4) - 3 * center,
                               8 * center - 33};
        }
    }
};
const Tables tables;

Bits pawn_control(Side c, Bits pawns) {
    constexpr Bits file_h = file_a << 7;
    return c == WHITE ? ((pawns & ~file_a) << 7) | ((pawns & ~file_h) << 9)
                      : ((pawns & ~file_a) >> 9) | ((pawns & ~file_h) >> 7);
}

struct PawnEntry {
    Bits pawns[2]{}, passers[2]{}, control[2]{};
    Score score[2]{};
    // King shelter depends only on the pawns and the king square. A search
    // repeats those pairs constantly, so the pawn entry remembers them.
    mutable Bits shelter_known[2]{};
    mutable int shelter_value[2][64]{};
};

const PawnEntry& pawn_structure(Bits white, Bits black) {
    static thread_local PawnEntry cache[4096];
    const Bits mix = white * 0x9e3779b97f4a7c15ULL ^ black * 0xd6e8feb86659fd93ULL;
    PawnEntry& e = cache[mix >> 52];
    if (e.pawns[WHITE] == white && e.pawns[BLACK] == black) return e;
    e = PawnEntry{};
    e.pawns[WHITE] = white; e.pawns[BLACK] = black;
    e.control[WHITE] = pawn_control(WHITE, white); e.control[BLACK] = pawn_control(BLACK, black);
    for (Side c : {WHITE, BLACK}) {
        const Side them = opposite(c);
        const Bits ours = e.pawns[c], theirs = e.pawns[them];
        Bits pawns = ours;
        while (pawns) {
            const int s = pop_lsb(pawns), f = file_of(s), r = relative_rank(c, s);
            const Score pst = tables.square[PAWN][s ^ (56 * int(c))];
            Score& sc = e.score[c];
            sc.add(material[PAWN].mg + pst.mg, material[PAWN].eg + pst.eg);
            const Bits neighbors = ours & tables.adjacent[f];
            const bool doubled = (ours & tables.forward[c][s]) != 0;
            const bool opposed = (theirs & tables.forward[c][s]) != 0;
            if (!neighbors) sc.add(opposed ? -10 : -16, -12);
            if (doubled) sc.add(-10, -18);
            const bool defended = (e.control[c] & bit(s)) != 0;
            const bool phalanx = (neighbors & (0xffULL << (rank_of(s) * 8))) != 0;
            if (defended || phalanx) sc.add(4 + r * 2, 2 + r * 3);
            const int next = s + (c == WHITE ? 8 : -8);
            if (neighbors && !(neighbors & tables.support[c][s]) && next >= 0 && next < 64 &&
                (e.control[them] & bit(next))) sc.add(opposed ? -7 : -13, -8);
            if (!doubled && !(theirs & tables.passed[c][s])) {
                constexpr int mid[] = {0, 2, 5, 12, 24, 42, 75, 0};
                constexpr int end[] = {0, 9, 16, 31, 55, 93, 152, 0};
                e.passers[c] |= bit(s);
                sc.add(mid[r], end[r]);
            }
        }
    }
    return e;
}

int shelter_at(const Position& p, Side c, int sq) {
    const int file = std::clamp(file_of(sq), 1, 6);
    const int rank = relative_rank(c, sq), step = c == WHITE ? 8 : -8;
    int safety = 0;
    for (int f = file - 1; f <= file + 1; ++f) {
        int probe = rank_of(sq) * 8 + f;
        int cover = 7, storm = 7;
        for (int r = rank + 1; r < 8 && r <= rank + 4; ++r) {
            probe += step;
            if (p.board[probe] == piece_of(c, PAWN) && cover == 7) cover = r - rank;
            if (p.board[probe] == piece_of(opposite(c), PAWN) && storm == 7) storm = r - rank;
        }
        constexpr int cover_bonus[] = {0, 13, 7, 0, -4, -5, -6, -8};
        safety += cover_bonus[cover];
        if (storm <= 3) safety -= (4 - storm) * (cover + 1 == storm ? 2 : 5);
    }
    return safety;
}

int shelter(const Position& p, Side c, int sq, const PawnEntry& entry) {
    if (entry.shelter_known[c] & bit(sq)) return entry.shelter_value[c][sq];
    const int value = shelter_at(p, c, sq);
    entry.shelter_known[c] |= bit(sq);
    entry.shelter_value[c][sq] = value;
    return value;
}

struct AttackMap {
    Bits all = 0, twice = 0, minor = 0, rook = 0, knight = 0, bishop = 0, queen = 0;
    int attackers = 0, pressure = 0;
    void add(Bits attack) {
        twice |= all & attack;
        all |= attack;
    }
};

Score evaluate_side(const Position& p, Side c, const PawnEntry& pawns, int& phase, AttackMap& map) {
    const Side them = opposite(c);
    const Bits occupied = p.occ[c] | p.occ[them];
    const Bits mobility_area = ~(p.occ[c] | pawns.control[them]);
    const int enemy_king = p.king[them];
    const Bits ring = tables.king[enemy_king] |
                      (relative_rank(them, enemy_king) == 0 ?
                       tables.king[enemy_king + (them == WHITE ? 8 : -8)] : 0);
    const Bits our_pawns = pawns.pawns[c];
    map.all = pawns.control[c];
    map.twice = c == WHITE ? ((our_pawns & ~file_a) << 7) & ((our_pawns & ~(file_a << 7)) << 9)
                           : ((our_pawns & ~file_a) >> 9) & ((our_pawns & ~(file_a << 7)) >> 7);
    map.add(tables.king[p.king[c]]);
    Score sc = pawns.score[c];
    auto pieces_of = [&](auto type_tag) {
        constexpr PieceType t = decltype(type_tag)::value;
        Bits pieces = p.bb[piece_of(c, t)];
        const int n = popcount(pieces);
        phase += phase_weight[t] * n;
        sc.add(material[t].mg * n, material[t].eg * n);
        if constexpr (t == BISHOP) {
            if ((pieces & dark_squares) && (pieces & ~dark_squares)) sc.add(31, 46);
        }
        while (pieces) {
            const int s = pop_lsb(pieces);
            const Score pst = tables.square[t][s ^ (56 * int(c))];
            sc.add(pst.mg, pst.eg);
            if constexpr (t == KING) continue;
            Bits attacks;
            if constexpr (t == KNIGHT) attacks = tables.knight[s];
            else if constexpr (t == BISHOP) attacks = bishop_attacks(s, occupied);
            else if constexpr (t == ROOK) attacks = rook_attacks(s, occupied);
            else attacks = bishop_attacks(s, occupied) | rook_attacks(s, occupied);
            map.add(attacks);
            if constexpr (t == KNIGHT || t == BISHOP) map.minor |= attacks;
            if constexpr (t == KNIGHT) map.knight |= attacks;
            if constexpr (t == BISHOP) map.bishop |= attacks;
            if constexpr (t == ROOK) map.rook |= attacks;
            if constexpr (t == QUEEN) map.queen |= attacks;
            constexpr int baseline[] = {0, 0, 4, 6, 7, 12};
            constexpr int mg_mobility[] = {0, 0, 4, 4, 2, 1};
            constexpr int eg_mobility[] = {0, 0, 4, 5, 4, 2};
            const int mobility = popcount(attacks & mobility_area) - baseline[t];
            sc.add(mobility * mg_mobility[t], mobility * eg_mobility[t]);
            if (attacks & ring) {
                constexpr int attack_weight[] = {0, 0, 3, 2, 3, 5};
                ++map.attackers;
                map.pressure += attack_weight[t] * popcount(attacks & ring);
            }
            if constexpr (t == KNIGHT || t == BISHOP) {
                if (relative_rank(c, s) >= 3 && (pawns.control[c] & bit(s)) &&
                    !(pawns.pawns[them] & tables.passed[c][s] & tables.adjacent[file_of(s)]))
                    sc.add(t == KNIGHT ? 22 : 12, 11);
            }
            if constexpr (t == ROOK) {
                const Bits file = file_a << file_of(s);
                if (!(file & pawns.pawns[c])) {
                    const bool open = !(file & pawns.pawns[them]);
                    sc.add(open ? 24 : 13, open ? 12 : 7);
                }
                if (attacks & p.bb[piece_of(c, ROOK)]) sc.add(5, 8);
            }
            if constexpr (t == QUEEN) {
                if (relative_rank(c, s) >= 2) {
                    // A queen sortie costs tempi while minor pieces are still at home.
                    const Bits homes = 0x66ULL << (c == WHITE ? 0 : 56);
                    const Bits minors = p.bb[piece_of(c, KNIGHT)] | p.bb[piece_of(c, BISHOP)];
                    sc.mg -= 5 * popcount(minors & homes);
                }
            }
        }
    };
    pieces_of(std::integral_constant<PieceType, KNIGHT>{});
    pieces_of(std::integral_constant<PieceType, BISHOP>{});
    pieces_of(std::integral_constant<PieceType, ROOK>{});
    pieces_of(std::integral_constant<PieceType, QUEEN>{});
    pieces_of(std::integral_constant<PieceType, KING>{});
    if (p.bb[piece_of(them, QUEEN)] || p.bb[piece_of(them, ROOK)]) {
        int cover = shelter(p, c, p.king[c], pawns);
        const int rights = p.rights >> (2 * int(c));
        const int home = 56 * int(c);
        if (rights & 1) cover = std::max(cover, shelter(p, c, home + 6, pawns) - 15);
        if (rights & 2) cover = std::max(cover, shelter(p, c, home + 2, pawns) - 18);
        sc.add(cover, 0);
    }
    Bits passers = pawns.passers[c];
    const Bits defenders = p.occ[them] & ~(pawns.pawns[them] | bit(p.king[them]));
    while (passers) {
        const int s = pop_lsb(passers), rank = relative_rank(c, s);
        const int front = s + (c == WHITE ? 8 : -8);
        if (front < 0 || front >= 64) continue;
        const int weight = std::max(0, rank - 2);
        const int king_support = distance(p.king[them], front) - distance(p.king[c], front);
        sc.eg += king_support * weight * 3;
        if (p.board[front] == EMPTY)
            sc.add(weight * 2, weight * 5);
        else
            sc.add(-weight * 3, -weight * 8);
        if (!defenders && !(occupied & tables.forward[c][s])) {
            const int promotion_square = file_of(s) + (c == WHITE ? 56 : 0);
            const int steps = 7 - rank - (rank == 1 ? 1 : 0);
            const int king_moves = steps + (p.side == them ? 1 : 0);
            if (distance(p.king[them], promotion_square) > king_moves)
                sc.eg += 135 + 13 * (6 - steps);
        }
    }
    return sc;
}

void threats(const Position& p, Side c, const AttackMap& ours, const AttackMap& theirs,
             const PawnEntry& pawns, Score& score) {
    const Side them = opposite(c);
    const Bits light = p.bb[piece_of(them, KNIGHT)] | p.bb[piece_of(them, BISHOP)];
    const Bits rooks = p.bb[piece_of(them, ROOK)], queens = p.bb[piece_of(them, QUEEN)];
    const Bits targets = light | rooks | queens;
    const Bits loose = ours.all & ~theirs.all;
    const Bits pawn_hits = pawns.control[c] & targets;
    const int minor_hits = popcount(ours.minor & (rooks | queens));
    const int rook_hits = popcount(ours.rook & queens);
    // Discount hanging-piece pressure when the victim has a tempo to escape.
    const int loose_count = popcount(loose & targets);
    const int danger = (p.side == c ? 27 : 15) * loose_count + 26 * popcount(pawn_hits)
                     + 18 * minor_hits + 13 * rook_hits;
    score.add(danger, danger * 3 / 4);
    if (ours.attackers < 2) return;
    const Bits ring = tables.king[p.king[them]];
    const Bits weak = ours.all & ~pawns.control[them] & (~theirs.all | (ours.twice & ~theirs.twice));
    const int weak_count = popcount(weak & ring);
    const int attack = ours.pressure + 3 * weak_count;
    const int danger_to_king = std::min(235, attack * std::min(attack, 32) / 5);
    score.mg += p.bb[piece_of(c, QUEEN)] ? danger_to_king : danger_to_king / 3;
}

void score_conversion(const Position& p, Side c, Score& score) {
    const Side them = opposite(c);
    if (p.occ[them] != bit(p.king[them]) || p.bb[piece_of(c, PAWN)]) return;
    const Bits bishops = p.bb[piece_of(c, BISHOP)];
    const Bits knights = p.bb[piece_of(c, KNIGHT)];
    const bool heavy = (p.bb[piece_of(c, QUEEN)] | p.bb[piece_of(c, ROOK)]) != 0;
    const bool bishop_pair = (bishops & dark_squares) && (bishops & ~dark_squares);
    if (!heavy && !bishop_pair && !(bishops && knights) && popcount(knights) <= 2) return;
    const int k = p.king[them];
    const int edge = std::min({file_of(k), 7 - file_of(k), rank_of(k), 7 - rank_of(k)});
    score.eg += 24 * (3 - edge) + 11 * (7 - distance(p.king[c], k));
    if (!heavy && !bishop_pair && bishops && knights) {
        const bool dark = (bishops & dark_squares) != 0;
        const int d = std::min(distance(k, dark ? 0 : 7), distance(k, dark ? 63 : 56));
        score.eg += 28 * (7 - d);
    }
}

#include "extra_eval_weights.inc"

using ExtraTerms = std::array<int, extra_feature_count>;

ExtraTerms extra_terms(const Position& p, Side c, const PawnEntry& pawns,
                       const AttackMap& ours, const AttackMap& theirs) {
    const Side them = opposite(c);
    const int king = p.king[them];
    const Bits occupied = p.occ[c] | p.occ[them];
    const Bits safe = ~p.occ[c] & (~theirs.all | (ours.twice & ~theirs.twice & ~pawns.control[them]));
    const Bits bishop_checks = bishop_attacks(king, occupied) & safe;
    const Bits rook_checks = rook_attacks(king, occupied) & safe;
    const Bits pressured = ours.twice & theirs.all & ~theirs.twice & ~pawns.control[them];
    const Bits minors = p.bb[piece_of(them, KNIGHT)] | p.bb[piece_of(them, BISHOP)];
    const Bits heavies = p.bb[piece_of(them, ROOK)] | p.bb[piece_of(them, QUEEN)];
    ExtraTerms result{
        popcount(ours.knight & tables.knight[king] & safe),
        popcount(ours.bishop & bishop_checks),
        popcount(ours.rook & rook_checks),
        popcount(ours.queen & (bishop_checks | rook_checks)),
        popcount(tables.king[king] & ~p.occ[them] & ours.all),
        popcount(minors & pressured),
        popcount(heavies & pressured),
    };
    const Bits rooks = p.bb[piece_of(c, ROOK)];
    Bits passers = pawns.passers[c];
    constexpr int safe_advance = 7, contested_advance = 8, connected = 9, rook_behind = 10;
    while (passers) {
        const int square = pop_lsb(passers);
        const int rank = relative_rank(c, square);
        if (rank < 4 || rank >= 7) continue;
        const Bits next = bit(square + (c == WHITE ? 8 : -8));
        if (!(next & (occupied | theirs.all))) result[safe_advance] += rank - 3;
        if ((next & (theirs.all | p.occ[them])) && !(next & ours.all)) result[contested_advance] += rank - 3;
        const Bits nearby_ranks = 0xffffffULL << (8 * (rank_of(square) - 1));
        if (pawns.passers[c] & tables.adjacent[file_of(square)] & nearby_ranks) result[connected] += rank - 3;
        if (rooks & tables.forward[them][square] & rook_attacks(square, occupied)) result[rook_behind] += rank - 3;
    }
    return result;
}

Bits attackers_to(const Position& p, int target, Side c, Bits occupied) {
    const Bits diagonal = p.bb[piece_of(c, BISHOP)] | p.bb[piece_of(c, QUEEN)];
    const Bits straight = p.bb[piece_of(c, ROOK)] | p.bb[piece_of(c, QUEEN)];
    Bits hits = tables.pawn[opposite(c)][target] & p.bb[piece_of(c, PAWN)];
    hits |= tables.knight[target] & p.bb[piece_of(c, KNIGHT)];
    hits |= tables.king[target] & p.bb[piece_of(c, KING)];
    if (occupied & diagonal) hits |= bishop_attacks(target, occupied) & diagonal;
    if (occupied & straight) hits |= rook_attacks(target, occupied) & straight;
    return hits & occupied;
}

} // namespace

static int evaluate_classical(const Position& p, EvalSample* sample) {
    if (popcount(p.occ[WHITE] | p.occ[BLACK]) == 3) {
        KpkResult kpk{};
        if (probe_kpk(p, kpk)) return kpk.score;
        MajorEndgame major{};
        if (probe_major_endgame(p, major)) return major.score;
    }
    const PawnEntry& pawns = pawn_structure(p.bb[WP], p.bb[BP]);
    int phase = 0;
    AttackMap white_map, black_map;
    Score white = evaluate_side(p, WHITE, pawns, phase, white_map);
    Score black = evaluate_side(p, BLACK, pawns, phase, black_map);
    threats(p, WHITE, white_map, black_map, pawns, white);
    threats(p, BLACK, black_map, white_map, pawns, black);
    score_conversion(p, WHITE, white);
    score_conversion(p, BLACK, black);
    phase = std::min(24, phase);
    int eg = white.eg - black.eg;
    const Side leader = eg > 0 ? WHITE : BLACK;
    const Bits bishops = p.bb[WB] | p.bb[BB];
    if (!(p.bb[WQ] | p.bb[BQ] | p.bb[WR] | p.bb[BR] | p.bb[WN] | p.bb[BN]) &&
        popcount(p.bb[WB]) == 1 && popcount(p.bb[BB]) == 1 &&
        (bishops & dark_squares) && (bishops & ~dark_squares)) eg = eg * 3 / 5;
    if (!(p.bb[piece_of(leader, PAWN)] | p.bb[piece_of(leader, ROOK)] | p.bb[piece_of(leader, QUEEN)])) {
        const Bits minors = p.bb[piece_of(leader, BISHOP)] | p.bb[piece_of(leader, KNIGHT)];
        if (popcount(minors) <= 1) eg /= 12;
        else if (popcount(minors) == 2 && !p.bb[piece_of(leader, BISHOP)] &&
                 p.occ[opposite(leader)] == bit(p.king[opposite(leader)])) eg /= 16;
    }
    int score = ((white.mg - black.mg) * phase + eg * (24 - phase)) / 24;
    const auto extra_white = extra_terms(p, WHITE, pawns, white_map, black_map);
    const auto extra_black = extra_terms(p, BLACK, pawns, black_map, white_map);
    int extra_middle = 0, extra_end = 0;
    for (int i = 0; i < extra_feature_count; ++i) {
        const int difference = extra_white[i] - extra_black[i];
        extra_middle += difference * extra_weights[i][0];
        extra_end += difference * extra_weights[i][1];
        if (sample) sample->terms[i] = std::int16_t(difference);
    }
    if (sample) sample->phase = std::int16_t(phase);
    score += (extra_middle * phase + extra_end * (24 - phase)) / 96;
    return (p.side == WHITE ? score : -score) + 7 + phase / 4;
}

int evaluate_compact(const Position&);

static int evaluate_fallback(const Position& p, EvalSample* sample, int pieces) {
    if (neural_ready()) {
        const int correction = evaluate_neural(p);
        if (!neural_residual()) return correction;
        return std::clamp(evaluate_classical(p, sample) + correction, -8000, 8000);
    }
    if (pieces <= 7 || !(p.bb[WP] | p.bb[BP])) return evaluate_classical(p, sample);
    return evaluate_classical(p, sample) + 75 * evaluate_compact(p) / 100;
}

static int evaluate_position(const Position& p, EvalSample* sample) {
    // Exact three-piece tables stay ahead of the network. Their scores depend
    // on the fifty-move clock, which the network does not see.
    const int pieces = popcount(p.occ[WHITE] | p.occ[BLACK]);
    if (pieces == 3) {
        KpkResult kpk{};
        if (probe_kpk(p, kpk)) return kpk.score;
        MajorEndgame major{};
        if (probe_major_endgame(p, major)) return major.score;
    }
    if (!sample && pieces >= 4 && nnue_v2::available())
        return nnue_v2::evaluate_standalone(p, pieces);
    const int weight = !sample && pieces >= 4 ? bucket_network_weight(pieces) : 0;
    if (weight == bucket_full_weight) return evaluate_bucket_network(p, pieces);
    const int fallback = evaluate_fallback(p, sample, pieces);
    if (!weight) return fallback;
    const int network = evaluate_bucket_network(p, pieces);
    return (fallback * (bucket_full_weight - weight) + network * weight) / bucket_full_weight;
}

int evaluate(const Position& p) {
    return evaluate_position(p, nullptr);
}

EvalSample sample_evaluation(const Position& p) {
    EvalSample sample;
    sample.score = std::int16_t(evaluate_position(p, &sample));
    return sample;
}

int see(const Position& p, Move move) {
    if (move & CASTLE) return 0;
    const int from = from_sq(move), target = to_sq(move);
    PieceType occupant = type_of(p.board[from]);
    const PieceType promo = promotion(move);
    const int victim_square = (move & EP) ? target + (p.side == WHITE ? -8 : 8) : target;
    int gain[64] = {exchange_value[type_of(p.board[victim_square])]};
    if (promo != NONE) {
        gain[0] += exchange_value[promo] - exchange_value[PAWN];
        occupant = promo;
    }
    Bits occupied = (p.occ[WHITE] | p.occ[BLACK]) & ~bit(from);
    occupied &= ~bit(victim_square);
    occupied |= bit(target);
    Side c = opposite(p.side);
    int depth = 0;
    while (occupant != KING) {
        const Bits attackers = attackers_to(p, target, c, occupied) & ~bit(target);
        if (!attackers) break;
        int origin = -1;
        PieceType attacker = NONE;
        for (int i = PAWN; i <= KING && origin < 0; ++i) {
            attacker = PieceType(i);
            Bits candidates = attackers & p.bb[piece_of(c, attacker)];
            while (candidates) {
                const int s = pop_lsb(candidates);
                const int king = attacker == KING ? target : p.king[c];
                // The exchanged piece on the target no longer belongs to its original side.
                const Bits after = occupied & ~bit(s);
                if (!(attackers_to(p, king, opposite(c), after) & ~bit(target))) {
                    origin = s;
                    break;
                }
            }
        }
        if (origin < 0) break;
        ++depth;
        gain[depth] = exchange_value[occupant] - gain[depth - 1];
        if (attacker == PAWN && relative_rank(c, target) == 7) {
            gain[depth] += exchange_value[QUEEN] - exchange_value[PAWN];
            attacker = QUEEN;
        }
        occupied &= ~bit(origin);
        occupant = attacker;
        c = opposite(c);
    }
    while (depth) {
        gain[depth - 1] = -std::max(-gain[depth - 1], gain[depth]);
        --depth;
    }
    return gain[0];
}

bool see_ge(const Position& p, Move move, int threshold) {
    if (move & CASTLE) return 0 >= threshold;
    const int from = from_sq(move), target = to_sq(move);
    const PieceType promo = promotion(move);
    const PieceType moved = type_of(p.board[from]);
    const int victim_sq = (move & EP) ? target + (p.side == WHITE ? -8 : 8) : target;
    const PieceType victim = type_of(p.board[victim_sq]);

    int swap = exchange_value[victim] + (promo != NONE ? exchange_value[promo] - exchange_value[PAWN] : 0) - threshold;
    if (swap < 0) return false;

    const PieceType first_occupant = promo != NONE ? promo : moved;
    swap = exchange_value[first_occupant] - swap;
    const bool back_rank = target < 8 || target >= 56;
    constexpr int promo_gain = exchange_value[QUEEN] - exchange_value[PAWN];
    if (swap <= (back_rank ? -promo_gain : 0)) return true;

    Bits occupied = ((p.occ[WHITE] | p.occ[BLACK]) ^ bit(from)) & ~bit(victim_sq);
    occupied |= bit(target);

    const Bits diag_sliders = p.bb[WB] | p.bb[WQ] | p.bb[BB] | p.bb[BQ];
    const Bits orth_sliders = p.bb[WR] | p.bb[WQ] | p.bb[BR] | p.bb[BQ];
    Bits attackers = (tables.pawn[BLACK][target] & p.bb[WP]) |
                     (tables.pawn[WHITE][target] & p.bb[BP]) |
                     (tables.knight[target] & (p.bb[WN] | p.bb[BN])) |
                     (tables.king[target] & (p.bb[WK] | p.bb[BK])) |
                     (bishop_attacks(target, occupied) & diag_sliders) |
                     (rook_attacks(target, occupied) & orth_sliders);
    attackers &= occupied;

    const Bits snipers[2] = {
        (slider_table.rook[p.king[WHITE]].empty_attacks & orth_sliders & p.occ[BLACK]) |
        (slider_table.bishop[p.king[WHITE]].empty_attacks & diag_sliders & p.occ[BLACK]),
        (slider_table.rook[p.king[BLACK]].empty_attacks & orth_sliders & p.occ[WHITE]) |
        (slider_table.bishop[p.king[BLACK]].empty_attacks & diag_sliders & p.occ[WHITE])
    };

    Side stm = opposite(p.side);
    int res = 1;
    for (;;) {
        const Bits stm_attackers = attackers & p.occ[stm];
        if (!stm_attackers) break;

        const Side opp = opposite(stm);
        PieceType pt = NONE;
        int origin = -1;
        for (int i = PAWN; i <= KING && origin < 0; ++i) {
            const PieceType candidate_pt = PieceType(i);
            Bits candidates = stm_attackers & p.bb[piece_of(stm, candidate_pt)];
            while (candidates) {
                const int s = pop_lsb(candidates);
                if (candidate_pt == KING) {
                    if (attackers & p.occ[opp]) continue;
                    origin = s;
                    pt = KING;
                    break;
                }
                if (snipers[stm]) {
                    const Bits after = occupied ^ bit(s);
                    const Bits opp_live = p.occ[opp] & after & ~bit(target);
                    if ((rook_attacks(p.king[stm], after) & orth_sliders & opp_live) ||
                        (bishop_attacks(p.king[stm], after) & diag_sliders & opp_live))
                        continue;
                }
                origin = s;
                pt = candidate_pt;
                break;
            }
        }
        if (origin < 0) break;

        if (pt == KING) return (res ^ 1) != 0;

        const PieceType att_pt = pt;
        if (pt == PAWN && back_rank) {
            swap += promo_gain;
            pt = QUEEN;
        }
        if (swap < res) break;

        res ^= 1;
        swap = exchange_value[pt] - swap;
        if (swap < (back_rank ? res - promo_gain : res)) break;

        occupied ^= bit(origin);
        if (att_pt == PAWN || att_pt == BISHOP || att_pt == QUEEN)
            attackers |= bishop_attacks(target, occupied) & diag_sliders;
        if (att_pt == ROOK || att_pt == QUEEN)
            attackers |= rook_attacks(target, occupied) & orth_sliders;
        attackers &= occupied;
        stm = opp;
    }
    return res != 0;
}

} // namespace aster
