#include "syzygy.hpp"
extern "C" {
#include "pyrrhic/tbprobe.h"
}

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>

extern "C" {
uint64_t aster_pyrrhic_knight(int sq) { return aster::knight_attack_mask(sq); }
uint64_t aster_pyrrhic_bishop(int sq, uint64_t occ) { return aster::bishop_attacks(sq, occ); }
uint64_t aster_pyrrhic_rook(int sq, uint64_t occ) { return aster::rook_attacks(sq, occ); }
uint64_t aster_pyrrhic_king(int sq) { return aster::king_attack_mask(sq); }
}

namespace aster::syzygy {
namespace {
std::mutex tb_init_mtx;
std::string loaded_path;
std::atomic<int> g_probe_depth{1};

void ensure_env_init() {
    static bool checked = false;
    if (checked) return;
    checked = true;
    if (const char* p = std::getenv("ASTER_SYZYGY_PATH")) {
        if (*p) init(p);
    }
}

Move match_pyrrhic_move(const Position& pos, PyrrhicMove pm, const MoveList& list) {
    const int from = int(PYRRHIC_MOVE_FROM(pm));
    const int to = int(PYRRHIC_MOVE_TO(pm));
    PieceType promo = NONE;
    if (PYRRHIC_MOVE_IS_QPROMO(pm)) promo = QUEEN;
    else if (PYRRHIC_MOVE_IS_RPROMO(pm)) promo = ROOK;
    else if (PYRRHIC_MOVE_IS_BPROMO(pm)) promo = BISHOP;
    else if (PYRRHIC_MOVE_IS_NPROMO(pm)) promo = KNIGHT;

    for (int i = 0; i < list.count; ++i) {
        const Move m = list.moves[i];
        if (from_sq(m) == from && to_sq(m) == to && promotion(m) == promo) {
            Undo u;
            Position copy = pos;
            if (copy.make(m, u)) return m;
        }
    }
    return 0;
}
} // namespace

bool init(const std::string& path) {
    std::lock_guard<std::mutex> lk(tb_init_mtx);
    loaded_path = path;
    if (path.empty()) {
        tb_free();
        return true;
    }
    return tb_init(path.c_str());
}

void set_probe_depth(int depth) {
    g_probe_depth.store(std::clamp(depth, 1, 100), std::memory_order_relaxed);
}

int probe_depth() {
    return g_probe_depth.load(std::memory_order_relaxed);
}

int max_pieces() {
    ensure_env_init();
    return TB_LARGEST;
}

WdlResult probe_wdl(const Position& pos) {
    ensure_env_init();
    if (TB_LARGEST < 3) return WDL_NONE;
    if (pos.rights || pos.halfmove) return WDL_NONE;
    const uint64_t occ = pos.occ[WHITE] | pos.occ[BLACK];
    if (popcount(occ) > TB_LARGEST) return WDL_NONE;

    const unsigned ep = pos.ep >= 0 ? unsigned(pos.ep) : 0u;
    const unsigned res = tb_probe_wdl(
        pos.occ[WHITE],
        pos.occ[BLACK],
        pos.bb[WK] | pos.bb[BK],
        pos.bb[WQ] | pos.bb[BQ],
        pos.bb[WR] | pos.bb[BR],
        pos.bb[WB] | pos.bb[BB],
        pos.bb[WN] | pos.bb[BN],
        pos.bb[WP] | pos.bb[BP],
        ep,
        pos.side == WHITE);
    if (res == TB_RESULT_FAILED) return WDL_NONE;
    switch (res) {
        case TB_LOSS: return WDL_LOSS;
        case TB_BLESSED_LOSS: return WDL_BLESSED_LOSS;
        case TB_DRAW: return WDL_DRAW;
        case TB_CURSED_WIN: return WDL_CURSED_WIN;
        case TB_WIN: return WDL_WIN;
        default: return WDL_NONE;
    }
}

Move probe_root_best(const Position& pos, int& wdl_out) {
    ensure_env_init();
    if (TB_LARGEST < 3 || pos.rights) return 0;
    const int pcs = popcount(pos.occ[WHITE] | pos.occ[BLACK]);
    if (pcs > TB_LARGEST) return 0;

    const unsigned ep = pos.ep >= 0 ? unsigned(pos.ep) : 0u;
    TbRootMoves root_moves{};
    if (!tb_probe_root_dtz(
            pos.occ[WHITE],
            pos.occ[BLACK],
            pos.bb[WK] | pos.bb[BK],
            pos.bb[WQ] | pos.bb[BQ],
            pos.bb[WR] | pos.bb[BR],
            pos.bb[WB] | pos.bb[BB],
            pos.bb[WN] | pos.bb[BN],
            pos.bb[WP] | pos.bb[BP],
            unsigned(pos.halfmove),
            ep,
            pos.side == WHITE,
            false,
            &root_moves) || root_moves.size == 0) {
        return 0;
    }

    const TbRootMove* best = &root_moves.moves[0];
    for (unsigned i = 1; i < root_moves.size; ++i) {
        if (root_moves.moves[i].tbRank > best->tbRank)
            best = &root_moves.moves[i];
    }

    // Decode Pyrrhic rank -> WDL sign
    wdl_out = best->tbRank > 0 ? WDL_WIN : (best->tbRank < 0 ? WDL_LOSS : WDL_DRAW);

    MoveList list;
    pos.generate(list);
    return match_pyrrhic_move(pos, best->move, list);
}

bool filter_root_wdl(const Position& pos, std::vector<Move>& moves, int& wdl_out) {
    ensure_env_init();
    if (TB_LARGEST < 3 || pos.rights) return false;
    const int pcs = popcount(pos.occ[WHITE] | pos.occ[BLACK]);
    if (pcs > TB_LARGEST) return false;

    const unsigned ep = pos.ep >= 0 ? unsigned(pos.ep) : 0u;
    TbRootMoves root_moves{};
    if (!tb_probe_root_wdl(
            pos.occ[WHITE],
            pos.occ[BLACK],
            pos.bb[WK] | pos.bb[BK],
            pos.bb[WQ] | pos.bb[BQ],
            pos.bb[WR] | pos.bb[BR],
            pos.bb[WB] | pos.bb[BB],
            pos.bb[WN] | pos.bb[BN],
            pos.bb[WP] | pos.bb[BP],
            unsigned(pos.halfmove),
            ep,
            pos.side == WHITE,
            true,
            &root_moves) || root_moves.size == 0) {
        return false;
    }

    int32_t max_rank = root_moves.moves[0].tbRank;
    for (unsigned i = 1; i < root_moves.size; ++i) {
        max_rank = std::max(max_rank, root_moves.moves[i].tbRank);
    }
    wdl_out = max_rank > 0 ? WDL_WIN : (max_rank < 0 ? WDL_LOSS : WDL_DRAW);

    MoveList list;
    pos.generate(list);
    std::vector<Move> optimal;
    optimal.reserve(root_moves.size);
    for (unsigned i = 0; i < root_moves.size; ++i) {
        if (root_moves.moves[i].tbRank != max_rank) continue;
        if (const Move m = match_pyrrhic_move(pos, root_moves.moves[i].move, list))
            optimal.push_back(m);
    }
    if (optimal.empty()) return false;

    if (moves.empty()) {
        moves = std::move(optimal);
        return true;
    }

    std::vector<Move> filtered;
    filtered.reserve(moves.size());
    for (Move m : moves) {
        if (std::find(optimal.begin(), optimal.end(), m) != optimal.end())
            filtered.push_back(m);
    }
    if (filtered.empty()) return false;
    moves = std::move(filtered);
    return true;
}

} // namespace aster::syzygy
