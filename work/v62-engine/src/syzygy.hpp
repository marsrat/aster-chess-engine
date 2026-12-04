#pragma once

#include "chess.hpp"
#include <string>
#include <vector>

namespace aster::syzygy {

enum WdlResult {
    WDL_NONE = -100,
    WDL_LOSS = -2,
    WDL_BLESSED_LOSS = -1,
    WDL_DRAW = 0,
    WDL_CURSED_WIN = 1,
    WDL_WIN = 2,
};

bool init(const std::string& path);
void set_probe_depth(int depth);
int probe_depth();
int max_pieces();
WdlResult probe_wdl(const Position& pos);
Move probe_root_best(const Position& pos, int& wdl_out);
bool filter_root_wdl(const Position& pos, std::vector<Move>& moves, int& wdl_out);

} // namespace aster::syzygy
