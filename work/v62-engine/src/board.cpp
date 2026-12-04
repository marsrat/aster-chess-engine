#include "chess.hpp"

#include <array>
#include <cassert>
#include <charconv>
#include <limits>
#include <sstream>
#include <string_view>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace aster {
namespace {

using Bits = std::uint64_t;
constexpr char pieceLetters[] = ".PNBRQKpnbrqk";
constexpr int fileStep[] = {1, -1, 0, 0, 1, -1, 1, -1};
constexpr int rankStep[] = {0, 0, 1, -1, 1, 1, -1, -1};
constexpr bool increasing[] = {true, false, true, false, true, true, false, false};
constexpr Bits square_bit(int sq) { return Bits{1} << sq; }
constexpr bool inside(int f, int r) { return unsigned(f) < 8 && unsigned(r) < 8; }

int first_square(Bits bits) {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long index;
    _BitScanForward64(&index, bits);
    return int(index);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bits);
#else
    return pop_lsb(bits);
#endif
}

int last_square(Bits bits) {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long index;
    _BitScanReverse64(&index, bits);
    return int(index);
#elif defined(__GNUC__) || defined(__clang__)
    return 63 - __builtin_clzll(bits);
#else
    int index = 0;
    while (bits >>= 1) ++index;
    return index;
#endif
}

// Ray masks include every square from the source to one edge, excluding the source.
struct Geometry {
    Bits ray[64][8]{}, knight[64]{}, kingMoves[64]{}, pawn[2][64]{};
    Bits between_bb[64][64]{}, line_bb[64][64]{};
    int rightsMask[64]{};
    Geometry() {
        constexpr int knightFiles[] = {1, 2, 2, 1, -1, -2, -2, -1};
        constexpr int knightRanks[] = {2, 1, -1, -2, -2, -1, 1, 2};
        for (int sq = 0; sq < 64; ++sq) {
            const int f = sq % 8, r = sq / 8;
            rightsMask[sq] = 15;
            for (int d = 0; d < 8; ++d) {
                int x = f + fileStep[d], y = r + rankStep[d];
                if (inside(x, y)) kingMoves[sq] |= square_bit(8 * y + x);
                while (inside(x, y)) {
                    ray[sq][d] |= square_bit(8 * y + x);
                    x += fileStep[d];
                    y += rankStep[d];
                }
                x = f + knightFiles[d];
                y = r + knightRanks[d];
                if (inside(x, y)) knight[sq] |= square_bit(8 * y + x);
            }
            for (Side s : {WHITE, BLACK}) {
                const int y = r + (s == WHITE ? 1 : -1);
                for (int dx : {-1, 1}) {
                    if (inside(f + dx, y)) pawn[s][sq] |= square_bit(y * 8 + f + dx);
                }
            }
        }
        for (int sq = 0; sq < 64; ++sq) {
            for (int d = 0; d < 8; ++d) {
                const int reverse = d ^ (d < 4 ? 1 : 3);
                const Bits line = ray[sq][d] | ray[sq][reverse] | square_bit(sq);
                Bits targets = ray[sq][d];
                while (targets) {
                    const int to = pop_lsb(targets);
                    between_bb[sq][to] = ray[sq][d] & ray[to][reverse];
                    line_bb[sq][to] = line;
                }
            }
        }
        rightsMask[4] &= ~3;
        rightsMask[0] &= ~2;
        rightsMask[7] &= ~1;
        rightsMask[60] &= ~12;
        rightsMask[56] &= ~8;
        rightsMask[63] &= ~4;
    }
};
const Geometry geo;

struct Zobrist {
    Bits piece[13][64]{}, castle[16]{}, epFile[8]{}, black{};
    Zobrist() {
        Bits state = 0x61CFD34BA7E25908ULL;
        auto next = [&] {
            Bits n = (state += 0x9E3779B97F4A7C15ULL);
            n = (n ^ (n >> 30)) * 0xBF58476D1CE4E5B9ULL;
            n = (n ^ (n >> 27)) * 0x94D049BB133111EBULL;
            return n ^ (n >> 31);
        };
        for (auto& row : piece) for (auto& value : row) value = next();
        for (auto& value : castle) value = next();
        for (auto& value : epFile) value = next();
        black = next();
    }
};
const Zobrist zob;

Bits ray_moves(int sq, int direction, Bits occupied) {
    const Bits ray = geo.ray[sq][direction];
    const Bits blockers = ray & occupied;
    if (!blockers) return ray;
    const int nearest = increasing[direction] ? first_square(blockers) : last_square(blockers);
    return ray ^ geo.ray[nearest][direction];
}

#include "sliding_magics.inc"

bool attacked_with(const Position& p, int sq, Side by, Bits occupied, Bits byPawns) {
    if ((geo.pawn[opposite(by)][sq] & byPawns) ||
        (geo.knight[sq] & p.bb[piece_of(by, KNIGHT)]) ||
        (geo.kingMoves[sq] & p.bb[piece_of(by, KING)])) return true;
    const Bits queens = p.bb[piece_of(by, QUEEN)];
    const Bits straight = queens | p.bb[piece_of(by, ROOK)];
    const Bits diagonal = queens | p.bb[piece_of(by, BISHOP)];
    return ((straight & slider_table.rook[sq].empty_attacks) && (straight & rook_attacks(sq, occupied))) ||
           ((diagonal & slider_table.bishop[sq].empty_attacks) && (diagonal & bishop_attacks(sq, occupied)));
}

// A raw FEN target persists after every double push. Only a legal capture
// changes repetition identity, including the horizontal discovered-check case.
Bits ep_hash(const Position& p) {
    if (p.ep < 0) return 0;
    const Side them = opposite(p.side);
    Bits takers = geo.pawn[them][p.ep] & p.bb[piece_of(p.side, PAWN)];
    if (!takers) return 0;
    const Bits victim = square_bit(p.ep + (p.side == WHITE ? -8 : 8));
    const Bits occupied = ((p.occ[WHITE] | p.occ[BLACK]) ^ victim) | square_bit(p.ep);
    while (takers) {
        const Bits after = occupied ^ square_bit(pop_lsb(takers));
        if (!attacked_with(p, p.king[p.side], them, after, p.bb[piece_of(them, PAWN)] ^ victim))
            return zob.epFile[p.ep % 8];
    }
    return 0;
}

template<bool update_key = true>
void remove_piece(Position& p, int square, Piece piece) {
    const Bits bit = square_bit(square);
    p.bb[piece] ^= bit;
    p.occ[color_of(piece)] ^= bit;
    if constexpr (update_key) p.key ^= zob.piece[piece][square];
    p.board[square] = EMPTY;
}

template<bool update_key = true>
void put_piece(Position& p, int square, Piece piece) {
    const Bits bit = square_bit(square);
    p.bb[piece] |= bit;
    p.occ[color_of(piece)] |= bit;
    if constexpr (update_key) p.key ^= zob.piece[piece][square];
    p.board[square] = piece;
}

template<bool update_key = true>
void move_piece(Position& p, int from, int to, Piece piece) {
    const Bits squares = square_bit(from) | square_bit(to);
    p.bb[piece] ^= squares;
    p.occ[color_of(piece)] ^= squares;
    if constexpr (update_key) p.key ^= zob.piece[piece][from] ^ zob.piece[piece][to];
    p.board[from] = EMPTY;
    p.board[to] = piece;
}

std::string square_text(int sq) {
    return {char('a' + sq % 8), char('1' + sq / 8)};
}

bool read_counter(const std::string& str, int minimum, int& result) {
    if (str.empty() || str.front() < '0' || str.front() > '9') return false;
    const auto end = str.data() + str.size();
    const auto parsed = std::from_chars(str.data(), end, result);
    return parsed.ec == std::errc{} && parsed.ptr == end && result >= minimum;
}

} // namespace

SliderTable::SliderTable() {
    unsigned offset = 0;
    auto add = [&](SliderIndex (&index)[64], const Bits (&magics)[64], int first) {
        for (int square = 0; square < 64; ++square) {
            SliderIndex& entry = index[square];
            entry.magic = magics[square];
            entry.offset = offset;
            for (int d = first; d < first + 4; ++d) {
                const Bits ray = geo.ray[square][d];
                if (!ray) continue;
                const int edge = increasing[d] ? last_square(ray) : first_square(ray);
                entry.empty_attacks |= ray;
                entry.mask |= ray ^ square_bit(edge);
            }
            const int bits = popcount(entry.mask);
            entry.shift = 64 - bits;
            offset += 1u << bits;
            Bits occupied = 0;
            do {
                Bits value = 0;
                for (int d = first; d < first + 4; ++d) value |= ray_moves(square, d, occupied);
                Bits& slot = attacks[entry(occupied)];
                assert(!slot || slot == value);
                slot = value;
                occupied = (occupied - entry.mask) & entry.mask;
            } while (occupied);
        }
    };
    add(rook, rook_magics, 0);
    add(bishop, bishop_magics, 4);
    assert(offset == sizeof attacks / sizeof attacks[0]);
}

const SliderTable slider_table;
const uint64_t (&line_bb)[64][64] = geo.line_bb;

uint64_t knight_attack_mask(int square) { return geo.knight[square]; }
uint64_t king_attack_mask(int square) { return geo.kingMoves[square]; }

bool Position::attacked(int sq, Side by) const {
    return attacked_with(*this, sq, by, occ[WHITE] | occ[BLACK], bb[piece_of(by, PAWN)]);
}

bool Position::in_check() const { return attacked(king[side], opposite(side)); }

namespace {

Bits slider_blockers(const Position& p, int king, Side attacker, Bits occupied) {
    const Bits queens = p.bb[piece_of(attacker, QUEEN)];
    Bits snipers = (slider_table.rook[king].empty_attacks &
                    (queens | p.bb[piece_of(attacker, ROOK)])) |
                   (slider_table.bishop[king].empty_attacks &
                    (queens | p.bb[piece_of(attacker, BISHOP)]));
    Bits blockers = 0;
    while (snipers) {
        const Bits between = geo.between_bb[king][pop_lsb(snipers)] & occupied;
        if (!(between & (between - 1))) blockers |= between;
    }
    return blockers & p.occ[p.side];
}

} // namespace

CheckPinInfo Position::check_pin_info(bool check) const {
    CheckPinInfo info;
    set_check_squares(info);
    set_check_blockers(info, check);
    return info;
}

void Position::set_check_squares(CheckPinInfo& info) const {
    const Side them = opposite(side);
    const Bits occupied = occ[side] | occ[them];
    const int ek = king[them];
    info.check_sq[NONE] = 0;
    info.check_sq[PAWN] = geo.pawn[them][ek];
    info.check_sq[KNIGHT] = geo.knight[ek];
    info.check_sq[BISHOP] = bishop_attacks(ek, occupied);
    info.check_sq[ROOK] = rook_attacks(ek, occupied);
    info.check_sq[QUEEN] = info.check_sq[BISHOP] | info.check_sq[ROOK];
    info.check_sq[KING] = 0;
}

void Position::set_check_blockers(CheckPinInfo& info, bool check) const {
    const Side them = opposite(side);
    const Bits occupied = occ[side] | occ[them];
    // Evasions use post-move king safety, so they never consume pinned.
    info.pinned = check ? 0 : slider_blockers(*this, king[side], them, occupied);
    info.dc_candidates = slider_blockers(*this, king[them], side, occupied);
}

bool Position::king_safe_after(Move m) const {
    const int from = from_sq(m), to = to_sq(m);
    const int our_king = king[side];
    const Side them = opposite(side);
    const Bits to_bit = square_bit(to);
    Bits occupied = (occ[side] | occ[them]) ^ square_bit(from);
    if (from == our_king && !(m & CASTLE))
        return !attacked_with(*this, to, them, occupied, bb[piece_of(them, PAWN)]);
    occupied |= to_bit;
    const Bits victim = m & EP ? square_bit(to + (side == WHITE ? -8 : 8)) : to_bit;
    if (m & EP) occupied &= ~victim;
    if (m & CASTLE) {
        occupied ^= square_bit(to > from ? from + 3 : from - 4);
        occupied |= square_bit((from + to) / 2);
    }
    const int sq = from == our_king ? to : our_king;
    if ((geo.pawn[side][sq] & bb[piece_of(them, PAWN)] & ~victim) ||
        (geo.knight[sq] & bb[piece_of(them, KNIGHT)] & ~victim) ||
        (geo.kingMoves[sq] & bb[piece_of(them, KING)])) return false;
    const Bits queens = bb[piece_of(them, QUEEN)];
    const Bits straight = (queens | bb[piece_of(them, ROOK)]) & ~victim;
    const Bits diagonal = (queens | bb[piece_of(them, BISHOP)]) & ~victim;
    return !(((straight & slider_table.rook[sq].empty_attacks) && (straight & rook_attacks(sq, occupied))) ||
             ((diagonal & slider_table.bishop[sq].empty_attacks) && (diagonal & bishop_attacks(sq, occupied))));
}

bool Position::gives_special_check(Move m, PieceType promoted) const {
    const int from = from_sq(m), to = to_sq(m);
    const Bits from_bit = square_bit(from), to_bit = square_bit(to);
    const int ek = king[opposite(side)];
    if (promoted) {
        const Bits occupied = (occ[WHITE] | occ[BLACK]) & ~from_bit;
        return ((promoted == ROOK || promoted == QUEEN) && (rook_attacks(ek, occupied) & to_bit)) ||
               ((promoted == BISHOP || promoted == QUEEN) && (bishop_attacks(ek, occupied) & to_bit));
    }
    Bits occupied = ((occ[WHITE] | occ[BLACK]) & ~from_bit) | to_bit;
    Bits rooks = bb[piece_of(side, ROOK)];
    if (m & EP) {
        occupied &= ~square_bit(to + (side == WHITE ? -8 : 8));
    } else {
        const Bits rook_from = square_bit(to > from ? from + 3 : from - 4);
        const Bits rook_to = square_bit((from + to) / 2);
        occupied ^= rook_from;
        occupied |= rook_to;
        rooks = (rooks ^ rook_from) | rook_to;
    }
    const Bits queens = bb[piece_of(side, QUEEN)];
    const Bits straight = rooks | queens;
    const Bits diagonal = bb[piece_of(side, BISHOP)] | queens;
    return ((straight & slider_table.rook[ek].empty_attacks) && (straight & rook_attacks(ek, occupied))) ||
           ((diagonal & slider_table.bishop[ek].empty_attacks) && (diagonal & bishop_attacks(ek, occupied)));
}

bool Position::set_fen(const std::string& description, std::string& error) {
    auto fail = [&](const char* reason) { error = reason; return false; };
    std::istringstream input(description);
    std::string layout, turn, castle, target, half, full, extra;
    if (!(input >> layout >> turn >> castle >> target >> half >> full) || (input >> extra))
        return fail("expected six FEN fields");
    Position p;
    int r = 7, f = 0;
    bool lastWasDigit = false;
    for (char ch : layout) {
        if (ch == '/') {
            if (f != 8 || r == 0) return fail("invalid FEN rank");
            f = 0;
            --r;
        } else if (ch >= '1' && ch <= '8') {
            if (lastWasDigit) return fail("adjacent empty-square counts");
            f += ch - '0';
            if (f > 8) return fail("rank is too wide");
        } else {
            const auto index = std::string_view(pieceLetters).find(ch);
            if (index == std::string_view::npos || !index || f >= 8)
                return fail("invalid piece placement");
            const Piece piece = Piece(index);
            if (type_of(piece) == PAWN && (r == 0 || r == 7))
                return fail("pawn on back rank");
            const int sq = r * 8 + f++;
            put_piece(p, sq, piece);
            if (type_of(piece) == KING) p.king[color_of(piece)] = sq;
        }
        lastWasDigit = ch >= '1' && ch <= '8';
    }
    if (r != 0 || f != 8) return fail("incomplete board");
    for (Side s : {WHITE, BLACK}) {
        if (popcount(p.bb[piece_of(s, KING)]) != 1) return fail("each side needs one king");
        if (popcount(p.occ[s]) > 16 || popcount(p.bb[piece_of(s, PAWN)]) > 8)
            return fail("too many pieces");
        int requiredPromotions = 0;
        for (PieceType kind : {KNIGHT, BISHOP, ROOK, QUEEN}) {
            const int extra = popcount(p.bb[piece_of(s, kind)]) - (kind == QUEEN ? 1 : 2);
            if (extra > 0) requiredPromotions += extra;
        }
        if (requiredPromotions + popcount(p.bb[piece_of(s, PAWN)]) > 8)
            return fail("too many promoted pieces");
    }
    if (turn == "b") p.side = BLACK;
    else if (turn != "w") return fail("invalid active color");
    if (p.attacked(p.king[opposite(p.side)], p.side)) return fail("inactive king is in check");

    if (castle != "-") {
        constexpr std::string_view flags = "KQkq";
        constexpr int rookHomes[] = {7, 0, 63, 56};
        for (char ch : castle) {
            const auto index = flags.find(ch);
            if (index == std::string_view::npos || (p.rights & (1 << index)))
                return fail("invalid castling rights");
            const Side s = index < 2 ? WHITE : BLACK;
            if (p.king[s] != (s == WHITE ? 4 : 60) || p.board[rookHomes[index]] != piece_of(s, ROOK))
                return fail("castling right without home king and rook");
            p.rights |= 1 << index;
        }
    }
    if (target != "-") {
        const char requiredRank = p.side == WHITE ? '6' : '3';
        if (target.size() != 2 || target[0] < 'a' || target[0] > 'h' || target[1] != requiredRank)
            return fail("invalid en passant target");
        p.ep = (requiredRank - '1') * 8 + target[0] - 'a';
        const int step = p.side == WHITE ? 8 : -8;
        if (p.board[p.ep] != EMPTY || p.board[p.ep + step] != EMPTY ||
            p.board[p.ep - step] != piece_of(opposite(p.side), PAWN))
            return fail("en passant target inconsistent with double push");
    }
    if (!read_counter(half, 0, p.halfmove) || !read_counter(full, 1, p.fullmove))
        return fail("invalid move counter");
    p.key ^= zob.castle[p.rights] ^ ep_hash(p);
    if (p.side == BLACK) p.key ^= zob.black;
    *this = p;
    error.clear();
    return true;
}

std::string Position::fen() const {
    std::string result;
    for (int r = 7; r >= 0; --r) {
        int emptyRun = 0;
        for (int f = 0; f < 8; ++f) {
            const Piece p = board[r * 8 + f];
            if (p == EMPTY) {
                ++emptyRun;
            } else {
                if (emptyRun) result += char('0' + emptyRun);
                emptyRun = 0;
                result += pieceLetters[p];
            }
        }
        if (emptyRun) result += char('0' + emptyRun);
        if (r) result += '/';
    }
    result += side == WHITE ? " w " : " b ";
    if (!rights) result += '-';
    for (int i = 0; i < 4; ++i) if (rights & (1 << i)) result += "KQkq"[i];
    result += ' ';
    result += ep < 0 ? "-" : square_text(ep);
    return result + " " + std::to_string(halfmove) + " " + std::to_string(fullmove);
}

void Position::generate(MoveList& list, bool tactical) const {
    list.count = 0;
    const Side them = opposite(side);
    const Bits occupied = occ[side] | occ[them];
    const Bits enemy = occ[them] & ~bb[piece_of(them, KING)];
    const int advance = side == WHITE ? 8 : -8;
    const int startRank = side == WHITE ? 1 : 6;
    const int promoteFromRank = side == WHITE ? 6 : 1;
    auto add_pawn = [&](int from, int to, Move flags) {
        if (from / 8 == promoteFromRank) {
            for (PieceType promote : {QUEEN, KNIGHT, ROOK, BISHOP})
                list.add(encode_move(from, to, promote, flags));
        } else {
            list.add(encode_move(from, to, NONE, flags));
        }
    };
    Bits pawns = bb[piece_of(side, PAWN)];
    while (pawns) {
        const int from = pop_lsb(pawns), to = from + advance;
        if (board[to] == EMPTY && (!tactical || from / 8 == promoteFromRank)) {
            add_pawn(from, to, 0);
            if (from / 8 == startRank && board[to + advance] == EMPTY)
                list.add(encode_move(from, to + advance, NONE, DOUBLE_PUSH));
        }
        const Bits attacks = geo.pawn[side][from];
        Bits targets = attacks & enemy;
        while (targets) add_pawn(from, pop_lsb(targets), CAPTURE);
        if (ep >= 0 && (attacks & square_bit(ep)))
            list.add(encode_move(from, ep, NONE, CAPTURE | EP));
    }
    const Bits allowed = tactical ? enemy : (~occupied | enemy);
    for (PieceType kind : {KNIGHT, BISHOP, ROOK, QUEEN, KING}) {
        Bits pieces = bb[piece_of(side, kind)];
        while (pieces) {
            const int from = pop_lsb(pieces);
            Bits targets = 0;
            if (kind == KNIGHT) targets = geo.knight[from];
            else if (kind == KING) targets = geo.kingMoves[from];
            else {
                if (kind != BISHOP) targets |= rook_attacks(from, occupied);
                if (kind != ROOK) targets |= bishop_attacks(from, occupied);
            }
            targets &= allowed;
            while (targets) {
                const int to = pop_lsb(targets);
                list.add(encode_move(from, to, NONE, board[to] == EMPTY ? 0u : CAPTURE));
            }
        }
    }
    const int available = (rights >> (2 * side)) & 3;
    if (tactical || !available) return;
    const int home = side == WHITE ? 4 : 60;
    if (attacked(home, them)) return;
    if ((available & 1) && board[home + 1] == EMPTY && board[home + 2] == EMPTY &&
        !attacked(home + 1, them))
        list.add(encode_move(home, home + 2, NONE, CASTLE));
    if ((available & 2) && board[home - 1] == EMPTY && board[home - 2] == EMPTY &&
        board[home - 3] == EMPTY && !attacked(home - 1, them))
        list.add(encode_move(home, home - 2, NONE, CASTLE));
}

void Position::generate_evasions(MoveList& list) const {
    list.count = 0;
    const Side them = opposite(side);
    const int ksq = king[side];
    const Bits occupied = occ[side] | occ[them];
    const Bits queens = bb[piece_of(them, QUEEN)];
    const Bits rooks = bb[piece_of(them, ROOK)] | queens;
    const Bits bishops = bb[piece_of(them, BISHOP)] | queens;
    const Bits checkers = (geo.pawn[side][ksq] & bb[piece_of(them, PAWN)]) |
                          (geo.knight[ksq] & bb[piece_of(them, KNIGHT)]) |
                          (rook_attacks(ksq, occupied) & rooks) |
                          (bishop_attacks(ksq, occupied) & bishops);

    Bits ktargets = geo.kingMoves[ksq] & ~occ[side];
    const Bits occ_no_king = occupied ^ square_bit(ksq);
    const Bits enemy_pawns = bb[piece_of(them, PAWN)];
    while (ktargets) {
        const int to = pop_lsb(ktargets);
        if (!attacked_with(*this, to, them, occ_no_king, enemy_pawns))
            list.add(encode_move(ksq, to, NONE, board[to] == EMPTY ? 0u : CAPTURE));
    }

    if (!checkers || (checkers & (checkers - 1))) return;

    const int checker_sq = first_square(checkers);
    const Bits between = geo.between_bb[ksq][checker_sq];

    const int advance = side == WHITE ? 8 : -8;
    const int startRank = side == WHITE ? 1 : 6;
    const int promoteFromRank = side == WHITE ? 6 : 1;
    auto add_pawn = [&](int from, int to, Move flags) {
        if (from / 8 == promoteFromRank) {
            for (PieceType promote : {QUEEN, KNIGHT, ROOK, BISHOP})
                list.add(encode_move(from, to, promote, flags));
        } else {
            list.add(encode_move(from, to, NONE, flags));
        }
    };

    if (between) {
        Bits pawns = bb[piece_of(side, PAWN)];
        while (pawns) {
            const int from = pop_lsb(pawns);
            const int to = from + advance;
            if (board[to] != EMPTY) continue;
            if (square_bit(to) & between) add_pawn(from, to, 0);
            if (from / 8 == startRank && board[to + advance] == EMPTY &&
                (square_bit(to + advance) & between))
                list.add(encode_move(from, to + advance, NONE, DOUBLE_PUSH));
        }
    }

    Bits pawn_caps = geo.pawn[them][checker_sq] & bb[piece_of(side, PAWN)];
    while (pawn_caps) add_pawn(pop_lsb(pawn_caps), checker_sq, CAPTURE);

    if (ep >= 0 && checker_sq == ep - advance) {
        Bits ep_caps = geo.pawn[them][ep] & bb[piece_of(side, PAWN)];
        while (ep_caps) list.add(encode_move(pop_lsb(ep_caps), ep, NONE, CAPTURE | EP));
    }

    const Bits target_mask = checkers | between;
    for (PieceType kind : {KNIGHT, BISHOP, ROOK, QUEEN}) {
        Bits pieces = bb[piece_of(side, kind)];
        while (pieces) {
            const int from = pop_lsb(pieces);
            Bits targets = 0;
            if (kind == KNIGHT) targets = geo.knight[from];
            else {
                if (kind != BISHOP) targets |= rook_attacks(from, occupied);
                if (kind != ROOK) targets |= bishop_attacks(from, occupied);
            }
            targets &= target_mask;
            while (targets) {
                const int to = pop_lsb(targets);
                list.add(encode_move(from, to, NONE, board[to] == EMPTY ? 0u : CAPTURE));
            }
        }
    }
}

void Position::generate_quiets(MoveList& list) const {
    list.count = 0;
    const Side them = opposite(side);
    const Bits occupied = occ[side] | occ[them];
    const Bits empty = ~occupied;
    const int advance = side == WHITE ? 8 : -8;
    const int startRank = side == WHITE ? 1 : 6;
    const int promoteFromRank = side == WHITE ? 6 : 1;
    Bits pawns = bb[piece_of(side, PAWN)];
    while (pawns) {
        const int from = pop_lsb(pawns);
        if (from / 8 == promoteFromRank) continue;
        const int to = from + advance;
        if (board[to] == EMPTY) {
            list.add(encode_move(from, to));
            if (from / 8 == startRank && board[to + advance] == EMPTY)
                list.add(encode_move(from, to + advance, NONE, DOUBLE_PUSH));
        }
    }
    for (PieceType kind : {KNIGHT, BISHOP, ROOK, QUEEN, KING}) {
        Bits pieces = bb[piece_of(side, kind)];
        while (pieces) {
            const int from = pop_lsb(pieces);
            Bits targets = 0;
            if (kind == KNIGHT) targets = geo.knight[from];
            else if (kind == KING) targets = geo.kingMoves[from];
            else {
                if (kind != BISHOP) targets |= rook_attacks(from, occupied);
                if (kind != ROOK) targets |= bishop_attacks(from, occupied);
            }
            targets &= empty;
            while (targets) list.add(encode_move(from, pop_lsb(targets)));
        }
    }
    const int available = (rights >> (2 * side)) & 3;
    if (!available) return;
    const int home = side == WHITE ? 4 : 60;
    if (attacked(home, them)) return;
    if ((available & 1) && board[home + 1] == EMPTY && board[home + 2] == EMPTY &&
        !attacked(home + 1, them))
        list.add(encode_move(home, home + 2, NONE, CASTLE));
    if ((available & 2) && board[home - 1] == EMPTY && board[home - 2] == EMPTY &&
        board[home - 3] == EMPTY && !attacked(home - 1, them))
        list.add(encode_move(home, home - 2, NONE, CASTLE));
}

template<bool verify_king>
bool Position::make_move(Move m, Undo& undo) {
    const int from = from_sq(m), to = to_sq(m);
    const Piece moved = board[from];
    const int epOffset = side == WHITE ? -8 : 8;
    const int victim = (m & EP) ? to + epOffset : to;
    undo = {key, rights, ep, halfmove, fullmove, board[victim]};
    key ^= ep_hash(*this) ^ zob.castle[rights];
    if (undo.captured != EMPTY) remove_piece(*this, victim, undo.captured);
    const PieceType promoted = promotion(m);
    if (promoted) {
        remove_piece(*this, from, moved);
        put_piece(*this, to, piece_of(side, promoted));
    } else {
        move_piece(*this, from, to, moved);
    }
    if (type_of(moved) == KING) king[side] = to;
    if (m & CASTLE) {
        const int rookFrom = to > from ? from + 3 : from - 4;
        const int rookTo = (from + to) / 2;
        const Piece rook = piece_of(side, ROOK);
        move_piece(*this, rookFrom, rookTo, rook);
    }
    if (verify_king && attacked(king[side], opposite(side))) {
        side = opposite(side);
        unmake(m, undo);
        return false;
    }
    rights &= geo.rightsMask[from] & geo.rightsMask[to];
    ep = (m & DOUBLE_PUSH) ? (from + to) / 2 : -1;
    if (type_of(moved) == PAWN || undo.captured != EMPTY) halfmove = 0;
    else if (halfmove < std::numeric_limits<int>::max()) ++halfmove;
    if (side == BLACK && fullmove < std::numeric_limits<int>::max()) ++fullmove;
    side = opposite(side);
    key ^= zob.black ^ zob.castle[rights] ^ ep_hash(*this);
    return true;
}

bool Position::make(Move m, Undo& undo) { return make_move<true>(m, undo); }

void Position::make_unchecked(Move m, Undo& undo) { make_move<false>(m, undo); }

void Position::unmake(Move m, const Undo& undo) {
    side = opposite(side);
    const int from = from_sq(m), to = to_sq(m);
    const Piece arrived = board[to];
    const PieceType promoted = promotion(m);
    const Piece moved = promoted ? piece_of(side, PAWN) : arrived;
    if (promoted) {
        remove_piece<false>(*this, to, arrived);
        put_piece<false>(*this, from, moved);
    } else {
        move_piece<false>(*this, to, from, moved);
    }
    if (type_of(moved) == KING) king[side] = from;
    if (undo.captured != EMPTY) {
        const int victim = (m & EP) ? to + (side == WHITE ? -8 : 8) : to;
        put_piece<false>(*this, victim, undo.captured);
    }
    if (m & CASTLE) {
        const Piece rook = piece_of(side, ROOK);
        move_piece<false>(*this, (from + to) / 2, to > from ? from + 3 : from - 4, rook);
    }
    rights = undo.rights;
    ep = undo.ep;
    halfmove = undo.halfmove;
    fullmove = undo.fullmove;
    key = undo.key;
}

void Position::make_null(Undo& undo) {
    undo = {key, rights, ep, halfmove, fullmove, EMPTY};
    key ^= zob.black ^ ep_hash(*this);
    ep = -1;
    if (halfmove < std::numeric_limits<int>::max()) ++halfmove;
    if (side == BLACK && fullmove < std::numeric_limits<int>::max()) ++fullmove;
    side = opposite(side);
}

void Position::unmake_null(const Undo& undo) {
    side = opposite(side);
    ep = undo.ep;
    halfmove = undo.halfmove;
    fullmove = undo.fullmove;
    key = undo.key;
}

bool Position::insufficient() const {
    if (bb[WP] | bb[BP] | bb[WR] | bb[BR] | bb[WQ] | bb[BQ]) return false;
    const Bits knights = bb[WN] | bb[BN], bishops = bb[WB] | bb[BB];
    const Bits minors = knights | bishops;
    if ((minors & (minors - 1)) == 0) return true;
    constexpr Bits light = 0x55AA55AA55AA55AAULL;
    return !knights && (!(bishops & light) || !(bishops & ~light));
}

std::string move_text(Move m) {
    if (!m) return "0000";
    std::string result = square_text(from_sq(m)) + square_text(to_sq(m));
    if (promotion(m)) result += " pnbrqk"[int(promotion(m))];
    return result;
}

Move parse_move(Position& p, const std::string& text) {
    if (text.length() != 4 && text.length() != 5) return 0;
    MoveList list;
    p.generate(list);
    for (int i = 0; i < list.count; ++i) {
        const Move move = list.moves[i];
        if (move_text(move) != text) continue;
        Undo u;
        if (!p.make(move, u)) return 0;
        p.unmake(move, u);
        return move;
    }
    return 0;
}

uint64_t perft(Position& p, int depth) {
    if (depth <= 0) return 1;
    MoveList list;
    if (p.in_check()) p.generate_evasions(list);
    else p.generate(list);
    uint64_t total = 0;
    for (int i = 0; i < list.count; ++i) {
        const Move m = list.moves[i];
        Undo u;
        if (!p.make(m, u)) continue;
        total += depth == 1 ? 1 : perft(p, depth - 1);
        p.unmake(m, u);
    }
    return total;
}

} // namespace aster
