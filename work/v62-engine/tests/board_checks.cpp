#include "chess.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
using namespace aster;

void require(bool ok, const std::string& why) {
    if (!ok) { std::cerr << why << '\n'; std::exit(1); }
}
Position read(const char* text) {
    Position p;
    std::string why;
    const bool ok = p.set_fen(text, why);
    require(ok, std::string("fen: ") + text + " " + why);
    return p;
}
void count(const char* text, int depth, uint64_t expected) {
    Position p = read(text);
    auto result = perft(p, depth);
    require(result == expected, "perft " + std::to_string(result) + " != " + std::to_string(expected) + " " + p.fen());
    std::cout << "perft " << depth << " = " << result << '\n';
}
bool same(const Position& a, const Position& b) {
    return a.fen() == b.fen() && a.key == b.key && a.king[0] == b.king[0] && a.king[1] == b.king[1] &&
        std::equal(a.bb, a.bb + 13, b.bb) && std::equal(a.occ, a.occ + 2, b.occ);
}

uint64_t reference_slider(int square, uint64_t blockers, bool diagonal) {
    constexpr int steps[2][4][2] = {
        {{0, 1}, {0, -1}, {1, 0}, {-1, 0}},
        {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}},
    };
    uint64_t attacks = 0;
    for (const auto& step : steps[diagonal]) {
        int f = square % 8 + step[0], r = square / 8 + step[1];
        while (unsigned(f) < 8 && unsigned(r) < 8) {
            const uint64_t target = uint64_t{1} << (8 * r + f);
            attacks |= target;
            if (target & blockers) break;
            f += step[0];
            r += step[1];
        }
    }
    return attacks;
}

void verify_slider_tables() {
    for (bool diagonal : {false, true}) {
        const auto lookup = diagonal ? bishop_attacks : rook_attacks;
        for (int square = 0; square < 64; ++square) {
            const uint64_t ray = reference_slider(square, 0, diagonal);
            uint64_t occupied = 0;
            do {
                require(lookup(square, occupied) == reference_slider(square, occupied, diagonal),
                        "slider lookup differs from ray walk");
                occupied = (occupied - ray) & ray;
            } while (occupied);
        }
    }
    std::cout << "Every rook and bishop ray occupancy passed\n";
}

std::vector<Move> verify_check_and_pin(Position& p) {
    const Position before = p;
    const auto ci = p.check_pin_info();
    const bool check = p.in_check();
    MoveList list;
    p.generate(list);
    std::vector<Move> choices;
    for (int i = 0; i < list.count; ++i) {
        const Move m = list.moves[i];
        const bool legal_fast = p.is_legal(m, ci.pinned, check);
        const bool check_fast = p.gives_check(m, ci);
        Undo u;
        const bool legal = p.make(m, u);
        if (legal_fast != legal)
            require(false, "is_legal mismatch: " + before.fen() + " " + move_text(m));
        if (legal) {
            if (check_fast != p.in_check())
                require(false, "gives_check mismatch: " + before.fen() + " " + move_text(m));
            Position fast = before;
            Undo fast_undo;
            fast.make_unchecked(m, fast_undo);
            require(same(fast, p), "make_unchecked differs from make");
            fast.unmake(m, fast_undo);
            require(same(fast, before), "make_unchecked/unmake");
            choices.push_back(m);
            p.unmake(m, u);
        }
        require(same(p, before), "make/unmake");
    }
    return choices;
}

int main() {
    verify_slider_tables();
    count(START_FEN, 5, 4865609);
    count("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603);
    count("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624);
    count("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333);
    count("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487);
    count("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594);
    Position pinned = read("4k3/8/8/r4pPK/8/8/8/8 w - f6 0 1");
    Position pinnedNo = read("4k3/8/8/r4pPK/8/8/8/8 w - - 0 1");
    require(pinned.key == pinnedNo.key && !parse_move(pinned, "g5f6"), "pinned ep hash");
    Position legal = read("4k3/8/8/5pPK/8/8/8/8 w - f6 0 1");
    Position legalNo = read("4k3/8/8/5pPK/8/8/8/8 w - - 0 1");
    require(legal.key != legalNo.key && parse_move(legal, "g5f6"), "legal ep hash");
    for (const char* fen : {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/8/8/r4pPK/8/8/8/8 w - f6 0 1",
        "8/8/8/R4pPk/8/8/8/4K3 w - f6 0 1",
        "7k/8/8/5pP1/4K3/8/8/8 w - f6 0 1",
        "5k2/8/8/8/8/8/8/R3K2R w KQ - 0 1",
        "4k2r/8/8/8/8/8/8/2K4R b k - 0 1",
        "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
        "3k1n2/6P1/8/8/8/8/p7/4K3 w - - 0 1",
        "4k3/8/8/8/3R4/3K4/8/3q4 w - - 0 1",
    }) {
        Position p = read(fen);
        verify_check_and_pin(p);
    }
    std::mt19937 engine(314159);
    for (int game = 0; game < 60; ++game) {
        Position p = read(START_FEN);
        for (int ply = 0; ply < 160; ++ply) {
            Position before = p;
            const auto choices = verify_check_and_pin(p);
            if (p.in_check()) {
                MoveList ev;
                p.generate_evasions(ev);
                std::vector<Move> ev_choices;
                for (int i = 0; i < ev.count; ++i) {
                    Undo u;
                    if (p.make(ev.moves[i], u)) {
                        ev_choices.push_back(ev.moves[i]);
                        p.unmake(ev.moves[i], u);
                    }
                    require(same(p, before), "evasion make/unmake");
                }
                auto a = choices;
                auto b = ev_choices;
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                require(a == b, "generate_evasions mismatch on " + p.fen());
            }
            if (choices.empty()) break;
            Undo u;
            p.make_null(u);
            p.unmake_null(u);
            require(same(p, before), "null/unmake");
            p.make(choices[engine() % choices.size()], u);
            require(same(p, read(p.fen().c_str())), "incremental update");
        }
    }
    std::cout << "ep keys and 60 seeded random playouts passed\n";
}

