// Fitted midgame and endgame coefficients in quarter centipawns.
constexpr int extra_weights[extra_feature_count][2] = {
    {103, -33}, // Safe knight checks
    {  4,  12}, // Safe bishop checks
    { 75,   3}, // Safe rook checks
    { 58, -61}, // Safe queen checks
    { 48, -54}, // Controlled king exits
    { 56,  22}, // Overloaded minors
    {  5,   3}, // Overloaded majors
    { 14,   6}, // Safe passer advances
    {-33, -64}, // Contested passer advances
    { 33,   7}, // Connected advanced passers
    { 40,  48}, // Rook behind passer
};
