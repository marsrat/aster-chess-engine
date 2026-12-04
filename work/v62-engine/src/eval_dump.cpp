#include "chess.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace aster;

// Reads one FEN per line and writes a little-endian int16 evaluation.
// With no network loaded this is the hand-written eval the residual net corrects.
int main() {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        Position pos;
        std::string error;
        int score = 0;
        if (!line.empty() && pos.set_fen(line, error))
            score = std::clamp(evaluate(pos), -32000, 32000);
        const auto packed = static_cast<std::int16_t>(score);
        std::cout.write(reinterpret_cast<const char*>(&packed), sizeof(packed));
    }
}
