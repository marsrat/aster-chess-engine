#include "chess.hpp"
#include "kpk.hpp"

#include <iostream>
#include <string>

using namespace aster;

int main() {
    struct Case { const char* fen; int sign, conversion, reset; };
    const Case cases[] = {
        {"7k/P7/8/8/8/8/8/4K3 w - - 99 1", 1, 1, 1},
        {"4k3/8/8/8/8/8/p7/7K b - - 99 1", 1, 1, 1},
        {"k7/P7/K7/8/8/8/8/8 b - - 0 1", 0, -1, -1}, // Stalemate.
        {"8/8/8/8/8/2k5/3P4/K7 b - - 0 1", 0, -1, -1}, // Kxd2.
        {"8/k1P5/2K5/8/8/8/8/8 w - - 0 1", 1, 1, 1}, // c8=R wins, c8=Q stalemates.
        {"2k5/2P5/2K5/8/8/8/8/8 w - - 0 1", 1, 5, 5},
        {"2k5/2P5/2K5/8/8/8/8/8 b - - 0 1", 0, -1, -1},
        {"8/8/8/7k/8/7K/1P6/8 b - - 80 1", -1, 38, 20},
        {"8/8/8/7k/8/7K/1P6/8 b - - 81 1", 0, -1, -1},
        {"8/6p1/k7/8/K7/8/8/8 w - - 80 1", -1, 38, 20}, // Color and file reflections.
    };
    for (const Case& test : cases) {
        Position p;
        std::string error;
        KpkResult hit{};
        if (!p.set_fen(test.fen, error) || !probe_kpk(p, hit) ||
            (hit.score > 0) - (hit.score < 0) != test.sign ||
            hit.conversion_plies != test.conversion || hit.reset_plies != test.reset ||
            evaluate(p) != hit.score) {
            std::cerr << "KPK failure: " << test.fen << " (" << error << ")\n";
            return 1;
        }
    }
    Position p;
    std::string error;
    KpkResult hit{};
    if (!p.set_fen(START_FEN, error) || probe_kpk(p, hit)) return 1;
    std::cout << "KPK promotion, opposition, normalization and fifty-move cases passed.\n";
}
