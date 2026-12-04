#pragma once

#include <array>
#include <cstdint>

namespace aster {

struct Position;
constexpr int extra_feature_count = 11;

struct EvalSample {
    std::int16_t score = 0;
    std::int16_t phase = 0;
    std::array<std::int16_t, extra_feature_count> terms{};
};

EvalSample sample_evaluation(const Position& pos);

} // namespace aster
