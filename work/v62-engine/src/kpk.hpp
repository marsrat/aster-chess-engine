#pragma once

namespace aster {

struct Position;
struct KpkResult {
    int score;             // Centipawns from the side-to-move perspective.
    int conversion_plies;  // Plies to winning promotion or mate; -1 for a draw.
    int reset_plies;       // Plies to a winning pawn push or mate; -1 for a draw.
};

bool probe_kpk(const Position& position, KpkResult& result);

} // namespace aster
