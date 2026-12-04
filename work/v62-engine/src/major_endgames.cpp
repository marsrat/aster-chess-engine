#include "major_endgames.hpp"
#include "chess.hpp"

namespace aster {
namespace {
#include "major_endgames_data.inc"

constexpr int transpose(int square) {
    return ((square & 7) << 3) | (square >> 3);
}
} // namespace

bool probe_major_endgame(const Position& p, MajorEndgame& result) {
    uint64_t sliders = p.bb[WQ] | p.bb[BQ] | p.bb[WR] | p.bb[BR];
    if (!sliders || popcount(p.occ[WHITE] | p.occ[BLACK]) != 3) return false;
    int square = pop_lsb(sliders);
    const Piece piece = p.board[square];
    const Side strong = color_of(piece);
    int attacker = p.king[strong], defender = p.king[opposite(strong)];
    const int reflection = ((square & 4) ? 7 : 0) | ((square & 32) ? 56 : 0);
    square ^= reflection;
    attacker ^= reflection;
    defender ^= reflection;
    if ((square & 7) > (square >> 3)) {
        square = transpose(square);
        attacker = transpose(attacker);
        defender = transpose(defender);
    }
    const int rank = square >> 3;
    const int folded = rank * (rank + 1) / 2 + (square & 7);
    const int index = (((2 * folded + int(p.side != strong)) * 64 + attacker) * 64 + defender);
    const bool queen = type_of(piece) == QUEEN;
    const auto* blocks = queen ? queen_blocks : rook_blocks;
    const auto* codes = queen ? queen_codes : rook_codes;
    const int distance = codes[8 * blocks[index / 8] + index % 8] - 1;
    if (distance < 0 || (distance && p.halfmove > 100 - distance)) {
        result = {0, -1};
    } else {
        const int magnitude = (queen ? 1300 : 800) - 7 * distance;
        result = {p.side == strong ? magnitude : -magnitude, distance};
    }
    return true;
}
} // namespace aster
