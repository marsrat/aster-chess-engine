#pragma once

#include "chess.hpp"

#include <array>
#include <cstdint>

namespace aster::nnue_v2 {

inline constexpr int kKingBuckets = 16;
inline constexpr int kFeaturesPerBucket = 768;
inline constexpr int kFeaturesPerBucketV4 = 772;
inline constexpr int kTotalFeatures = kKingBuckets * kFeaturesPerBucket;
inline constexpr int kTotalFeaturesV4 = kKingBuckets * kFeaturesPerBucketV4;
inline constexpr int kHidden = 1024;
inline constexpr int kOutputBuckets = 8;
inline constexpr int kMaxPly = 100;

bool available();

struct DirtyChange {
    Piece sub_pc[2]{EMPTY, EMPTY};
    int sub_sq[2]{0, 0};
    Piece add_pc[2]{EMPTY, EMPTY};
    int add_sq[2]{0, 0};
    int n_sub = 0;
    int n_add = 0;
};

struct alignas(64) AccState {
    alignas(64) std::int16_t side[2][kHidden]{};
    alignas(32) std::int32_t psqt[2][kOutputBuckets]{};
    std::uint8_t transform[2]{0, 0};
    std::uint8_t bucket[2]{0, 0};
    std::uint8_t rights{0};
    bool computed[2]{false, false};
    DirtyChange delta{};
};

struct alignas(64) FinnySlot {
    alignas(64) std::int16_t acc[kHidden]{};
    alignas(32) std::int32_t psqt[kOutputBuckets]{};
    uint64_t bb[13]{};
    std::uint8_t rights = 0;
    bool valid = false;
};

struct EvaluatorContext {
    std::array<AccState, kMaxPly> stack{};
    FinnySlot finny[2][2][kOutputBuckets * 2]{}; // [side][flip_x][king_bucket 0..15]
};

void reset_root(EvaluatorContext& ctx, const Position& pos);
void push_move(EvaluatorContext& ctx, int next_acc_ply, const Position& after_pos, Move m, const Undo& u);
int evaluate(EvaluatorContext& ctx, int acc_ply, const Position& pos, int piece_count);
int evaluate_standalone(const Position& pos, int piece_count);

} // namespace aster::nnue_v2
