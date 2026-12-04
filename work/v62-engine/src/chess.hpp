#pragma once

#include <cstdint>
#include <string>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace aster {

using std::uint64_t;
using Move = std::uint32_t;
enum Side : int { WHITE, BLACK };
enum PieceType : int { NONE, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum Piece : unsigned char { EMPTY, WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK };
enum MoveFlag : Move { CAPTURE = 1u << 15, EP = 1u << 16, CASTLE = 1u << 17, DOUBLE_PUSH = 1u << 18 };
constexpr Side opposite(Side s) { return s == WHITE ? BLACK : WHITE; }
constexpr PieceType type_of(Piece p) { return PieceType(p > WK ? p - 6 : p); }
constexpr Side color_of(Piece p) { return p >= BP ? BLACK : WHITE; }
constexpr Piece piece_of(Side s, PieceType t) { return t == NONE ? EMPTY : Piece(int(t) + 6 * int(s)); }
constexpr Move encode_move(int from, int to, PieceType promo = NONE, Move flags = 0) {
    return Move(from) | (Move(to) << 6) | (Move(promo) << 12) | flags;
}
constexpr int from_sq(Move m) { return int(m & 63); }
constexpr int to_sq(Move m) { return int((m >> 6) & 63); }
constexpr PieceType promotion(Move m) { return PieceType((m >> 12) & 7); }
inline int popcount(uint64_t bits) {
#if defined(_MSC_VER) && defined(_M_X64)
    return int(__popcnt64(bits));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(bits);
#else
    int n = 0;
    while (bits) { bits &= bits - 1; ++n; }
    return n;
#endif
}
inline int pop_lsb(uint64_t& bits) {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long index;
    _BitScanForward64(&index, bits);
#elif defined(__GNUC__) || defined(__clang__)
    const int index = __builtin_ctzll(bits);
#else
    int index = 0;
    while (((bits >> index) & 1u) == 0) ++index;
#endif
    bits &= bits - 1;
    return int(index);
}

struct MoveList {
    Move moves[256];
    int count = 0;
    void add(Move m) { moves[count++] = m; }
};

struct Undo {
    uint64_t key;
    int rights, ep, halfmove, fullmove;
    Piece captured;
};

inline constexpr const char* START_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

extern const uint64_t (&line_bb)[64][64];

struct CheckPinInfo {
    uint64_t pinned, dc_candidates;
    uint64_t check_sq[7];
};

struct Position {
    Piece board[64]{};
    uint64_t bb[13]{}, occ[2]{}, key = 0;
    int king[2] = {-1, -1};
    Side side = WHITE;
    int rights = 0, ep = -1, halfmove = 0, fullmove = 1;

    bool set_fen(const std::string&, std::string& error);
    std::string fen() const;
    void generate(MoveList&, bool tactical = false) const;
    void generate_quiets(MoveList&) const;
    void generate_evasions(MoveList&) const;
    bool attacked(int sq, Side by) const;
    bool in_check() const;
    CheckPinInfo check_pin_info(bool check = false) const;
    void set_check_squares(CheckPinInfo&) const;
    void set_check_blockers(CheckPinInfo&, bool check) const;
    // Move generation validates castling rights and transit before these calls.
    bool is_legal(Move m, uint64_t pinned) const { return is_legal(m, pinned, in_check()); }
    bool is_legal(Move m, uint64_t pinned, bool check) const {
        const int from = from_sq(m);
        if (!check && !(m & EP) && from != king[side])
            return !(pinned & (uint64_t{1} << from)) ||
                   (line_bb[king[side]][from] & (uint64_t{1} << to_sq(m)));
        return king_safe_after(m);
    }
    bool gives_check(Move m, const CheckPinInfo& ci) const {
        const int from = from_sq(m), to = to_sq(m);
        const PieceType promoted = promotion(m);
        const PieceType kind = promoted ? promoted : type_of(board[from]);
        const uint64_t to_bit = uint64_t{1} << to;
        if (ci.check_sq[kind] & to_bit) return true;
        if ((ci.dc_candidates & (uint64_t{1} << from)) &&
            !(line_bb[king[opposite(side)]][from] & to_bit)) return true;
        return (promoted || (m & (EP | CASTLE))) && gives_special_check(m, promoted);
    }
    bool make(Move, Undo&);
    void make_unchecked(Move, Undo&);
    void unmake(Move, const Undo&);
    void make_null(Undo&);
    void unmake_null(const Undo&);
    bool insufficient() const;

private:
    bool king_safe_after(Move) const;
    bool gives_special_check(Move, PieceType promoted) const;
    template<bool verify_king> bool make_move(Move, Undo&);
};

struct SliderIndex {
    uint64_t mask = 0;
    uint64_t magic = 0;
    uint64_t empty_attacks = 0;
    unsigned shift = 0;
    unsigned offset = 0;
    unsigned operator()(uint64_t occupied) const {
        return offset + unsigned(((occupied & mask) * magic) >> shift);
    }
};

// Magic sliding attacks. The tables are filled once at startup; the lookup
// itself is inline so evaluation can keep the multiply and the load together.
struct SliderTable {
    SliderIndex rook[64];
    SliderIndex bishop[64];
    uint64_t attacks[102400 + 5248]{};
    SliderTable();
};

extern const SliderTable slider_table;
uint64_t knight_attack_mask(int square);
uint64_t king_attack_mask(int square);

inline uint64_t rook_attacks(int square, uint64_t occupied) {
    return slider_table.attacks[slider_table.rook[square](occupied)];
}
inline uint64_t bishop_attacks(int square, uint64_t occupied) {
    return slider_table.attacks[slider_table.bishop[square](occupied)];
}

std::string move_text(Move);
Move parse_move(Position&, const std::string&);
uint64_t perft(Position&, int);
int evaluate(const Position&);
int see(const Position&, Move);
bool see_ge(const Position&, Move, int threshold = 0);

} // namespace aster
