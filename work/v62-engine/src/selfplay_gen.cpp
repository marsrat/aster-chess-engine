#include "chess.hpp"
#include "search.hpp"
#include "../../v59-data/format.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace aster;
using aster::data::Record32;

namespace {

struct PendingSample {
    Position pos;
    int stm_cp = 0;
    bool is_mate = false;
};

Record32 pack_record(const Position& pos, int stm_cp, double wdl, std::uint16_t flags) {
    Record32 rec{};
    uint64_t occ = pos.occ[WHITE] | pos.occ[BLACK];
    rec.occ = occ;
    rec.stm = std::uint8_t(pos.side);
    rec.count = std::uint8_t(popcount(occ));
    rec.cp = std::int16_t(std::clamp(stm_cp, -30000, 30000));
    rec.wdl_q15 = std::uint16_t(std::clamp(std::lround(wdl * 32768.0), 0L, 32768L));
    rec.flags = flags;
    int idx = 0;
    while (occ) {
        const int sq = pop_lsb(occ);
        const std::uint8_t code = std::uint8_t(pos.board[sq] - WP);
        rec.pieces[idx >> 1] |= std::uint8_t(code << (4 * (idx & 1)));
        ++idx;
    }
    return rec;
}

std::vector<Move> collect_legal(Position& pos) {
    MoveList list;
    pos.generate(list);
    std::vector<Move> out;
    out.reserve(list.count);
    Undo u;
    for (int i = 0; i < list.count; ++i) {
        if (pos.make(list.moves[i], u)) {
            pos.unmake(list.moves[i], u);
            out.push_back(list.moves[i]);
        }
    }
    return out;
}

bool parse_score_line(const std::string& msg, int& score_cp, bool& is_mate) {
    if (msg.rfind("info ", 0) != 0) return false;
    const auto p = msg.find(" score ");
    if (p == std::string::npos) return false;
    std::istringstream ss(msg.substr(p + 7));
    std::string kind;
    int val = 0;
    if (!(ss >> kind >> val)) return false;
    if (kind == "cp") {
        score_cp = val;
        is_mate = false;
        return true;
    }
    if (kind == "mate") {
        score_cp = val > 0 ? 10000 : -10000;
        is_mate = true;
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: selfplay_gen out.bin games nodes threads [seed=42] [scale=400] [fen_out]\n";
        return 1;
    }
    const std::string out_path = argv[1];
    const int total_games = std::stoi(argv[2]);
    const uint64_t node_limit = std::stoull(argv[3]);
    const int num_threads = std::clamp(std::stoi(argv[4]), 1, 64);
    const uint64_t base_seed = argc >= 6 ? std::stoull(argv[5]) : 42ULL;
    const double eval_scale = argc >= 7 ? std::stod(argv[6]) : 400.0;
    const std::string fen_path = argc >= 8 ? argv[7] : "";

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::cerr << "Cannot open output: " << out_path << "\n";
        return 1;
    }
    std::ofstream fen_out;
    if (!fen_path.empty()) {
        fen_out.open(fen_path);
        if (!fen_out) {
            std::cerr << "Cannot open fen output: " << fen_path << "\n";
            return 1;
        }
    }

    std::mutex io_mtx;
    std::atomic<int> games_started{0};
    std::atomic<int> games_done{0};
    std::atomic<uint64_t> samples_written{0};
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    workers.reserve(std::size_t(num_threads));
    for (int wid = 0; wid < num_threads; ++wid) {
        workers.emplace_back([&, wid] {
            Searcher engine;
            engine.resize_hash(8);
            std::mt19937_64 rng(base_seed ^ (uint64_t(wid + 1) * 0x9E3779B97F4A7C15ULL));
            std::vector<Record32> local_buf;
            local_buf.reserve(8192);
            std::vector<std::string> local_fens;
            local_fens.reserve(4096);

            auto flush_local = [&] {
                if (local_buf.empty() && local_fens.empty()) return;
                std::lock_guard<std::mutex> lk(io_mtx);
                if (!local_buf.empty()) {
                    out.write(reinterpret_cast<const char*>(local_buf.data()),
                              std::streamsize(local_buf.size() * sizeof(Record32)));
                    samples_written.fetch_add(local_buf.size(), std::memory_order_relaxed);
                    local_buf.clear();
                }
                if (fen_out && !local_fens.empty()) {
                    for (const auto& f : local_fens) fen_out << f << '\n';
                    local_fens.clear();
                }
            };

            for (;;) {
                const int gid = games_started.fetch_add(1, std::memory_order_relaxed);
                if (gid >= total_games) break;

                engine.clear();
                Position pos;
                std::string err;
                pos.set_fen(START_FEN, err);
                std::vector<uint64_t> history{pos.key};

                const int random_plies = 4 + int(rng() % 7); // 4..10 opening plies
                bool aborted_open = false;
                for (int p = 0; p < random_plies; ++p) {
                    const auto leg = collect_legal(pos);
                    if (leg.empty()) { aborted_open = true; break; }
                    const Move rm = leg[rng() % leg.size()];
                    Undo u;
                    pos.make(rm, u);
                    if (!pos.halfmove || pos.rights != u.rights) history.clear();
                    history.push_back(pos.key);
                    if (pos.insufficient() || pos.halfmove >= 100) { aborted_open = true; break; }
                }
                if (aborted_open) continue;

                std::vector<PendingSample> game_samples;
                game_samples.reserve(128);
                double white_res = 0.5;
                int resign_streak = 0;
                int resign_sign = 0;
                int draw_streak = 0;
                bool terminated = false;

                for (int ply = random_plies; ply < 260; ++ply) {
                    if (pos.insufficient() || pos.halfmove >= 100 ||
                        std::count(history.begin(), history.end(), pos.key) >= 3) {
                        white_res = 0.5;
                        terminated = true;
                        break;
                    }
                    const auto leg = collect_legal(pos);
                    if (leg.empty()) {
                        if (pos.in_check())
                            white_res = (pos.side == WHITE) ? 0.0 : 1.0;
                        else
                            white_res = 0.5;
                        terminated = true;
                        break;
                    }

                    // 2.5% early exploration noise before ply 18 to broaden lines
                    if (ply < 18 && (rng() % 40 == 0) && leg.size() > 1) {
                        const Move rm = leg[rng() % leg.size()];
                        Undo u;
                        pos.make(rm, u);
                        if (!pos.halfmove || pos.rights != u.rights) history.clear();
                        history.push_back(pos.key);
                        resign_streak = 0;
                        draw_streak = 0;
                        continue;
                    }

                    Limits lim;
                    lim.nodes = node_limit;
                    std::atomic<bool> stop{false};
                    int last_cp = 0;
                    bool last_mate = false;
                    std::string best_str;
                    engine.run(pos, history, lim, stop, [&](const std::string& msg) {
                        parse_score_line(msg, last_cp, last_mate);
                        if (msg.rfind("bestmove ", 0) == 0) best_str = msg.substr(9);
                    });

                    Move best_m = parse_move(pos, best_str);
                    if (!best_m) best_m = leg[0];

                    const int pcs = popcount(pos.occ[WHITE] | pos.occ[BLACK]);
                    const bool is_quiet_bm = !(best_m & CAPTURE) && promotion(best_m) == NONE;
                    if (!pos.in_check() && pcs >= 4 && (is_quiet_bm || (rng() % 5) < 2)) {
                        // Avoid noisy immediate first-ply random-opening blowouts
                        if (ply > random_plies || std::abs(last_cp) < 500) {
                            game_samples.push_back({pos, last_cp, last_mate});
                            if (fen_out) local_fens.push_back(pos.fen());
                        }
                    }

                    // Clean adjudication
                    const int white_cp = (pos.side == WHITE) ? last_cp : -last_cp;
                    const int rthresh = pcs <= 7 ? 1400 : 1000;
                    if (last_mate || std::abs(white_cp) >= rthresh) {
                        const int sg = white_cp > 0 ? 1 : -1;
                        resign_streak = (sg == resign_sign) ? (resign_streak + 1) : 1;
                        resign_sign = sg;
                        if (resign_streak >= (last_mate ? 2 : 5)) {
                            white_res = (resign_sign > 0) ? 1.0 : 0.0;
                            terminated = true;
                            break;
                        }
                    } else {
                        resign_streak = 0;
                    }

                    if (ply >= 90 && pcs >= 6 && std::abs(white_cp) <= 15) {
                        if (++draw_streak >= 10) {
                            white_res = 0.5;
                            terminated = true;
                            break;
                        }
                    } else {
                        draw_streak = 0;
                    }

                    Undo u;
                    pos.make(best_m, u);
                    if (!pos.halfmove || pos.rights != u.rights) history.clear();
                    history.push_back(pos.key);
                }
                if (!terminated) white_res = 0.5;

                for (const auto& smp : game_samples) {
                    const double g_wdl = (smp.pos.side == WHITE) ? white_res : (1.0 - white_res);
                    const double s_wdl = smp.is_mate
                        ? (smp.stm_cp > 0 ? 1.0 : 0.0)
                        : 1.0 / (1.0 + std::exp(-std::clamp(double(smp.stm_cp) / eval_scale, -20.0, 20.0)));
                    const double blended = 0.5 * s_wdl + 0.5 * g_wdl;
                    local_buf.push_back(pack_record(smp.pos, smp.stm_cp, blended, 4));
                }
                if (local_buf.size() >= 4096) flush_local();

                const int gd = games_done.fetch_add(1, std::memory_order_relaxed) + 1;
                if (gd % 500 == 0) {
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::lock_guard<std::mutex> lk(io_mtx);
                    std::cout << "Games " << gd << "/" << total_games
                              << " samples=" << samples_written.load(std::memory_order_relaxed)
                              << " (" << int(gd / std::max(sec, 0.1)) << " games/s, " << int(sec) << "s)" << std::endl;
                }
            }
            flush_local();
        });
    }
    for (auto& w : workers) w.join();
    out.flush();
    std::cout << "Done: games=" << games_done.load()
              << " total_samples=" << samples_written.load() << " -> " << out_path << std::endl;
    return out ? 0 : 1;
}
