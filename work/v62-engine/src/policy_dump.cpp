#include "move_policy.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    using namespace aster;
    try {
        if (!quiet_policy_available()) throw std::runtime_error("Set ASTER_MOVE_POLICY to a trained model");
        std::string fen, error;
        while (std::getline(std::cin, fen)) {
            Position pos;
            if (!pos.set_fen(fen, error)) throw std::runtime_error(error);
            const QuietMovePolicy policy(pos);
            MoveList moves;
            pos.generate(moves);
            for (int i = 0; i < moves.count; ++i) {
                const Move move = moves.moves[i];
                if ((move & (CAPTURE | CASTLE)) || promotion(move) != NONE) continue;
                Undo undo;
                if (!pos.make(move, undo)) continue;
                pos.unmake(move, undo);
                std::cout << move_text(move) << ':' << policy.score(move) << ' ';
            }
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
