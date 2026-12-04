#include "board_threats.hpp"

#include <iostream>
#include <string>

int main() {
    std::string fen, error;
    while (std::getline(std::cin, fen)) {
        aster::Position pos;
        if (!pos.set_fen(fen, error)) {
            std::cerr << error << '\n';
            return 1;
        }
        const auto views = aster::board_threat_features(pos);
        for (const auto& view : views)
            for (const auto feature : view)
                std::cout << feature << ' ';
        std::cout << '\n';
    }
}
