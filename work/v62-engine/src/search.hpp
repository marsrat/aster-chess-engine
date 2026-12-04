#pragma once

#include "chess.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace aster {

struct Limits {
    int depth = 0;
    std::uint64_t nodes = 0;
    std::int64_t soft_ms = -1;
    std::int64_t hard_ms = -1;
    bool adaptive_time = false;
    bool infinite = false;
    int multipv = 1;
    std::vector<Move> root_moves;
    std::chrono::steady_clock::time_point started{};
};

class Searcher {
public:
    Searcher();
    ~Searcher();
    void resize_hash(std::size_t mb);
    void set_threads(int count);
    void clear();
    void run(Position pos, const std::vector<std::uint64_t>& history,
             const Limits& limits, std::atomic<bool>& stop,
             const std::function<void(const std::string&)>& emit);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace aster
