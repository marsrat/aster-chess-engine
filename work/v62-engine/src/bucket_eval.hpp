#pragma once

namespace aster {

struct Position;
inline constexpr int bucket_full_weight = 4;
int bucket_network_weight(int piece_count);
int evaluate_bucket_network(const Position&, int piece_count);

} // namespace aster
