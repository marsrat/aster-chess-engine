#include "chess.hpp"
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace aster;
// Isolate the evaluator from the move generator and FEN parser.
Position placement(const char* text) {
    Position p;
    const std::string pieces = ".PNBRQKpnbrqk";
    int square = 56;
    for (char c : std::string(text)) {
        if (c == '/') square -= 16;
        else if (std::isdigit(c)) square += c - '0';
        else {
            Piece pc = Piece(pieces.find(c));
            p.board[square] = pc;
            p.bb[pc] |= 1ULL << square;
            p.occ[color_of(pc)] |= 1ULL << square;
            if (type_of(pc) == KING) p.king[color_of(pc)] = square;
            ++square;
        }
    }
    return p;
}

int main() {
    struct Case {const char* pos; Move move; int expected;};
    const Case cases[] = {
        {"4k3/8/8/3q4/4P3/8/8/4K3", encode_move(28,35,NONE,CAPTURE), 960},
        {"4k3/8/2p5/3p4/4Q3/8/8/4K3", encode_move(28,35,NONE,CAPTURE), -860},
        {"2k5/8/2p5/3p4/4Q3/8/8/2R1K3", encode_move(28,35,NONE,CAPTURE), 100},
        {"3r3k/8/8/3pP3/8/8/8/K7", encode_move(36,43,NONE,CAPTURE|EP), 0},
        {"7k/4P3/8/8/8/8/8/K7", encode_move(52,60,QUEEN), 860},
        {"8/8/2k5/3p4/4Q3/8/8/3R1K2", encode_move(28,35,NONE,CAPTURE), 100},
        {"7k/8/8/8/8/8/p6K/1r2R3", encode_move(4,1,NONE,CAPTURE), -860},
    };
    for (const auto& test : cases) {
        const Position p = placement(test.pos);
        const int score = see(p, test.move);
        if (score != test.expected) {
            std::cerr << test.pos << ": " << score << " expected " << test.expected << '\n';
            return 1;
        }
        if (!see_ge(p, test.move, test.expected) || see_ge(p, test.move, test.expected + 1)) {
            std::cerr << test.pos << ": see_ge mismatch at threshold " << test.expected << '\n';
            return 1;
        }
    }
    for (const auto& test : cases) {
        Position p = placement(test.pos), flipped;
        flipped.side = BLACK;
        for (int s = 0; s < 64; ++s) {
            const Piece pc = p.board[s];
            if (pc == EMPTY) continue;
            const int t = s ^ 56;
            const Side c = opposite(color_of(pc));
            const Piece other = piece_of(c, type_of(pc));
            flipped.board[t] = other;
            flipped.bb[other] |= 1ULL << t;
            flipped.occ[c] |= 1ULL << t;
            if (type_of(pc) == KING) flipped.king[c] = t;
        }
        if (evaluate(p) != evaluate(flipped)) {
            std::cerr << "asymmetric evaluation: " << test.pos << '\n';
            return 1;
        }
        const Move m = test.move;
        const Move reverse = (m & ~4095U) | encode_move(from_sq(m) ^ 56, to_sq(m) ^ 56);
        if (see(flipped, reverse) != test.expected) {
            std::cerr << "asymmetric exchange: " << test.pos << '\n';
            return 1;
        }
        if (!see_ge(flipped, reverse, test.expected) || see_ge(flipped, reverse, test.expected + 1)) {
            std::cerr << "asymmetric see_ge: " << test.pos << '\n';
            return 1;
        }
    }
    std::cout << "7 static exchanges, 7 mirrored exchanges and 7 mirrored evaluations passed.\n";
}
