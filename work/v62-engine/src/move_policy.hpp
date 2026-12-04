#pragma once

#include "chess.hpp"

#include <array>

namespace aster {

bool quiet_policy_available();

class QuietMovePolicy {
    static constexpr int lane_count = 64;
    using Context = std::array<std::int16_t, lane_count>;
    Context active{};
    const Context* move_weights = nullptr;
    const std::int16_t* prior = nullptr;
    int transform = 0;

public:
    explicit QuietMovePolicy(const Position&);
    int score(Move) const;
};

} // namespace aster
