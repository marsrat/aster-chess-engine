#pragma once

namespace aster {
struct Position;

struct MajorEndgame {
    int score;
    int mate_plies;
};

// Returns a side-to-move score. A negative mate_plies value denotes a draw.
bool probe_major_endgame(const Position&, MajorEndgame&);
} // namespace aster
