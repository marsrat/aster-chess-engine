#include "chess.hpp"
#include "kpk.hpp"

namespace aster {
namespace {
#include "kpk_data.inc"
}

bool probe_kpk(const Position& p, KpkResult& result) {
    uint64_t pawns = p.bb[WP] | p.bb[BP];
    if (!pawns || popcount(p.occ[WHITE] | p.occ[BLACK]) != 3) return false;
    const Side strong = p.bb[WP] ? WHITE : BLACK;
    int pawn = pop_lsb(pawns), wk = p.king[strong], bk = p.king[opposite(strong)];
    // Reflect a black pawn towards rank eight and fold files e-h onto a-d.
    const int reflection = (strong == BLACK ? 56 : 0) ^ ((pawn & 7) >= 4 ? 7 : 0);
    pawn ^= reflection; wk ^= reflection; bk ^= reflection;
    const int rank = pawn / 8;
    if (rank < 1 || rank > 6) return false;
    const int slot = (rank - 1) * 4 + pawn % 8;
    const int index = ((slot * 2 + int(p.side != strong)) * 64 + wk) * 64 + bk;
    const int code = kpk_codes[kpk_blocks[index / 8] * 8 + index % 8];
    const int packed = kpk_distance[code];
    const int conversion = packed >> 8, reset = packed & 255;
    if (!code || (reset > 0 && p.halfmove > 100 - reset)) {
        result = {0, -1, -1};
    } else {
        const int value = 450 - 2 * conversion;
        result = {p.side == strong ? value : -value, conversion, reset};
    }
    return true;
}

} // namespace aster
