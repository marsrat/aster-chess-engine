#include "chess.hpp"


#include <iostream>
#include <thread>

namespace aster { int evaluate_compact(const Position&); }

using namespace aster;

namespace {
struct Fixture {
    const char* fen;
    int delta;
};

// Reference scores were computed independently from the exported integers.
constexpr Fixture fixtures[] = {
    {START_FEN, 5},
    {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", -33},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", -117},
    {"4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 16", -57},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", -9},
    {"7k/P7/8/8/8/8/1P6/4K3 w - - 0 1", -51},
    {"Q6k/8/8/8/8/8/1P6/4K3 b - - 0 1", 80},
};

bool check(const Fixture& fixture) {
    Position p;
    std::string error;
    if (!p.set_fen(fixture.fen, error)) {
        std::cerr << error << '\n';
        return false;
    }
    const int delta = evaluate_compact(p);
    if (delta == fixture.delta) return true;
    std::cerr << fixture.fen << " expected " << fixture.delta << " got " << delta << '\n';
    return false;
}
} // namespace

int main() {
    for (int i : {0, 1, 2, 3, 1, 4, 0, 5, 6, 5, 0})
        if (!check(fixtures[i])) return 1;

    bool clean_thread = false;
    std::thread worker([&] {
        clean_thread = check(fixtures[6]) && check(fixtures[2]) && check(fixtures[0]);
    });
    worker.join();
    if (!clean_thread) return 1;

    Position start;
    std::string error;
    if (!start.set_fen(START_FEN, error)) return 1;
    Undo undo;
    const Move move = parse_move(start, "e2e4");
    if (!move || !start.make(move, undo) || evaluate_compact(start) != -33) return 1;
    start.unmake(move, undo);
    if (evaluate_compact(start) != 5) return 1;
    std::cout << "Quantized evaluation agrees across fresh, repeated and undone positions.\n";
}

