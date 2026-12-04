#include "chess.hpp"
#include "major_endgames.hpp"

#include <iostream>

using namespace aster;

int main() {
    struct Case {
        const char* fen;
        int sign, mate_plies;
    };
    const Case fixtures[] = {
        {"7k/8/5KQ1/8/8/8/8/8 w - - 99 1", 1, 1},
        {"7k/6Q1/5K2/8/8/8/8/8 b - - 100 1", -1, 0},
        {"8/8/8/8/8/5kq1/8/7K b - - 99 1", 1, 1},
        {"7k/8/6K1/8/8/8/8/R7 w - - 99 1", 1, 1},
        {"7k/8/6K1/8/8/8/8/R7 w - - 100 1", 0, -1},
        {"7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 0, -1},
        {"8/8/8/8/8/2k5/3Q4/K7 b - - 0 1", 0, -1},
        {"8/8/8/8/8/2k5/2R5/K7 b - - 0 1", 0, -1},
    };
    for (const auto& fixture : fixtures) {
        Position pos;
        std::string error;
        MajorEndgame hit{};
        if (!pos.set_fen(fixture.fen, error) || !probe_major_endgame(pos, hit) ||
            hit.mate_plies != fixture.mate_plies ||
            (hit.score > 0) - (hit.score < 0) != fixture.sign || evaluate(pos) != hit.score) {
            std::cerr << "Failed at " << fixture.fen << ' ' << error
                      << " score " << hit.score << " plies " << hit.mate_plies << '\n';
            return 1;
        }
    }
    Position start;
    std::string error;
    MajorEndgame unused{};
    if (!start.set_fen(START_FEN, error) || probe_major_endgame(start, unused)) return 1;
    std::cout << "Major-piece mates, draws, color reflection and clock boundaries passed.\n";
}
