#include "board_threats.hpp"

namespace aster {

threats::Views board_threat_features(const Position& pos) {
    using threats::Bits;
    threats::PieceMasks pieces{}, attacks{};
    const Bits occupied = pos.occ[WHITE] | pos.occ[BLACK];
    constexpr Bits a_file = 0x0101010101010101ULL;
    constexpr Bits h_file = a_file << 7;
    for (const Side side : {WHITE, BLACK}) {
        const auto mask = [&](PieceType type) {
            const auto occupied_by_type = pos.bb[piece_of(side, type)];
            pieces[side][type - PAWN] = occupied_by_type;
            return occupied_by_type;
        };
        const auto pawns = mask(PAWN);
        attacks[side][PAWN - PAWN] = side == WHITE ?
            ((pawns & ~a_file) << 7) | ((pawns & ~h_file) << 9) :
            ((pawns & ~a_file) >> 9) | ((pawns & ~h_file) >> 7);
        auto knights = mask(KNIGHT);
        auto bishops = mask(BISHOP);
        auto rooks = mask(ROOK);
        auto queens = mask(QUEEN);
        mask(KING);
        while (knights) attacks[side][KNIGHT - PAWN] |= knight_attack_mask(pop_lsb(knights));
        while (bishops) attacks[side][BISHOP - PAWN] |= bishop_attacks(pop_lsb(bishops), occupied);
        while (rooks) attacks[side][ROOK - PAWN] |= rook_attacks(pop_lsb(rooks), occupied);
        while (queens) {
            const int square = pop_lsb(queens);
            attacks[side][QUEEN - PAWN] |= rook_attacks(square, occupied) | bishop_attacks(square, occupied);
        }
        attacks[side][KING - PAWN] = king_attack_mask(pos.king[side]);
    }
    const std::array<int, 2> flip = {(pos.king[WHITE] & 4) ? 7 : 0,
                                     56 ^ ((pos.king[BLACK] & 4) ? 7 : 0)};
    return threats::encode(pieces, attacks, pos.side, flip, pop_lsb);
}

} // namespace aster
