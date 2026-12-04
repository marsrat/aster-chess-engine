#pragma once

namespace aster {
struct Position;

// HalfKP features, shared by the trainer and the engine.
// Piece codes are our P,N,B,R,Q then their P,N,B,R,Q,K. Our king is the index,
// not a feature. Squares and the king are flipped vertically for Black.
constexpr int kHalfKpKings = 64;
constexpr int kHalfKpCodes = 11;
constexpr int kHalfKpPieceFeatures = kHalfKpKings * kHalfKpCodes * 64;
constexpr int kHalfKpFeatures = kHalfKpPieceFeatures + 4;
constexpr int kHalfKpHidden = 256;
constexpr int kHalfKpL2 = 64;
constexpr int kHalfKpShared = 6 * 64;
constexpr int kHalfKpQa = 255;
constexpr int kHalfKpQb = 64;
constexpr int kHalfKpQs = 64;

inline int halfkp_piece_feature(int perspective, int king, int piece_color, int piece_type, int square) {
    if (piece_color == perspective && piece_type == 6) return -1;
    const int code = (piece_color == perspective ? 0 : 5) + piece_type - 1;
    const int flip = perspective ? 56 : 0;
    return ((king ^ flip) * kHalfKpCodes + code) * 64 + (square ^ flip);
}

// Castling bit 0 is White kingside, then White queenside, Black kingside, Black queenside.
inline int halfkp_castle_feature(int perspective, int bit) {
    const bool ours = (perspective == 0) == (bit < 2);
    const int side_bit = bit & 1;
    return kHalfKpPieceFeatures + (ours ? side_bit : 2 + side_bit);
}

int evaluate_neural(const Position&);
bool neural_ready();
// True when the loaded net is a correction added to the hand-written eval.
bool neural_residual();
} // namespace aster
