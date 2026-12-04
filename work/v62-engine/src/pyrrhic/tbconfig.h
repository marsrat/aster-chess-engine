#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline int pyrrhic_popcount_impl(uint64_t x) {
    return __builtin_popcountll(x);
}

static inline int pyrrhic_lsb_impl(uint64_t x) {
    return __builtin_ctzll(x);
}

static inline int pyrrhic_poplsb_impl(uint64_t* x) {
    const int sq = __builtin_ctzll(*x);
    *x &= *x - 1;
    return sq;
}

// Pyrrhic defines PYRRHIC_BLACK=0, PYRRHIC_WHITE=1, a1=0..h8=63
static inline uint64_t pyrrhic_pawn_attacks_impl(int sq, int color) {
    const uint64_t a_file = 0x0101010101010101ULL;
    const uint64_t h_file = a_file << 7;
    const uint64_t bit = 1ULL << sq;
    if (color) { // PYRRHIC_WHITE (attacks rank + 1)
        return ((bit & ~a_file) << 7) | ((bit & ~h_file) << 9);
    }
    return ((bit & ~a_file) >> 9) | ((bit & ~h_file) >> 7);
}

uint64_t aster_pyrrhic_knight(int sq);
uint64_t aster_pyrrhic_bishop(int sq, uint64_t occ);
uint64_t aster_pyrrhic_rook(int sq, uint64_t occ);
uint64_t aster_pyrrhic_king(int sq);

#ifdef __cplusplus
}
#endif

#define PYRRHIC_POPCOUNT(x)              (pyrrhic_popcount_impl(x))
#define PYRRHIC_LSB(x)                   (pyrrhic_lsb_impl(x))
#define PYRRHIC_POPLSB(x)                (pyrrhic_poplsb_impl(x))

#define PYRRHIC_PAWN_ATTACKS(sq, c)      (pyrrhic_pawn_attacks_impl((sq), (c)))
#define PYRRHIC_KNIGHT_ATTACKS(sq)       (aster_pyrrhic_knight(sq))
#define PYRRHIC_BISHOP_ATTACKS(sq, occ)  (aster_pyrrhic_bishop((sq), (occ)))
#define PYRRHIC_ROOK_ATTACKS(sq, occ)    (aster_pyrrhic_rook((sq), (occ)))
#define PYRRHIC_QUEEN_ATTACKS(sq, occ)   (aster_pyrrhic_bishop((sq), (occ)) | aster_pyrrhic_rook((sq), (occ)))
#define PYRRHIC_KING_ATTACKS(sq)         (aster_pyrrhic_king(sq))
