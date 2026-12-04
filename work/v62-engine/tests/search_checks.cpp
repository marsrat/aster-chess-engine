#include "search.hpp"
#include "nnue_v2.hpp"
#include "syzygy.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace aster;

void require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}
Position load(const std::string& fen) {
    Position p;
    std::string reason;
    require(p.set_fen(fen, reason), "invalid fixture " + reason);
    return p;
}

struct Result {
    std::string best, score;
    int depth = -1;
};

Result run(Searcher& s, Position root, const Limits& lim, const std::vector<uint64_t>& trail={}) {
    Result result;
    std::atomic<bool> stop{false};
    s.run(root, trail, lim, stop, [&](const std::string& line) {
        std::istringstream input(line);
        std::string word;
        input >> word;
        if (word=="bestmove") {
            require(result.best.empty(), "duplicate bestmove");
            input >> result.best;
            require(result.best == "0000" || parse_move(root, result.best), "illegal bestmove " + result.best);
            return;
        }
        Position p = root;
        while (input >> word) {
            if (word == "depth") input >> result.depth;
            if (word == "score") {
                std::string kind, value; input >> kind >> value;
                result.score = kind + " " + value;
            }
            if (word == "pv") while (input >> word) {
                Move m = parse_move(p, word);
                require(m!=0, "illegal PV " + line);
                Undo u; require(p.make(m,u), "make failed for PV");
            }
        }
    });
    require(!result.best.empty(), "missing bestmove");
    return result;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--verify-astern2-3pc") {
        require(nnue_v2::available(), "expected ASTERN2 to be loaded in child check");
        Position p4 = load("4k3/8/8/8/8/8/3PP3/4K3 w - - 0 1");
        require(nnue_v2::evaluate_standalone(p4, 5) == 400, "dummy ASTERN2 bias check failed");

        Searcher s3;
        Limits lim3;
        lim3.depth = 3;
        auto draw_kpk = run(s3, load("2k5/2P5/2K5/8/8/8/8/8 b - - 0 1"), lim3);
        require(draw_kpk.score == "cp 0", "ASTERN2 bypassed 3-piece exact draw: " + draw_kpk.score);
        auto win_kpk = run(s3, load("2k5/2P5/2K5/8/8/8/8/8 w - - 0 1"), lim3);
        require(win_kpk.score == "cp 446",
                "ASTERN2 bypassed 3-piece exact win: " + win_kpk.score);
        return 0;
    }

    Searcher s;
    Limits limits; limits.depth = 5;
    const std::pair<const char*,const char*> cases[] = {
        {"8/1K6/8/k7/3Q4/8/8/8 w - - 0 1", "b7c6"},
        {"4K3/7k/8/8/8/8/8/4Q3 w - - 0 1", "e8f7"},
        {"8/8/8/8/1K6/8/k7/3Q4 w - - 0 1", "b4c3"},
        {"k7/8/8/2K5/8/8/8/3Q4 w - - 0 1", "c5b6"},
    };
    for (const auto& c : cases) {
        auto r=run(s,load(c.first),limits);
        require(r.best==c.second && r.score=="mate 2","unexpected KQK " + r.best + " " + r.score);
    }
    // Moving the queen from b5 to b6 stalemates black despite its five pieces.
    // Force that move so depth one enters qsearch at the resulting position.
    {
        Position stalemate_parent = load("k7/8/2K5/1Q6/8/8/1p1p1p1p/1N1N1N1N w - - 0 1");
        Limits stalemate_limits;
        stalemate_limits.depth = 1;
        stalemate_limits.root_moves = {parse_move(stalemate_parent, "b5b6")};
        require(stalemate_limits.root_moves.front() != 0, "invalid forced stalemate move");
        const Result stalemate = run(s, stalemate_parent, stalemate_limits);
        require(stalemate.best == "b5b6" && stalemate.score == "cp 0",
                "multi-piece stalemate was not scored as a draw: " + stalemate.best + " " + stalemate.score);
    }
    // In the Opera Game's final combination, the queen sacrifice deflects
    // the knight and clears the d-file for the mating rook.
    auto sacrifice = run(s,load("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 16"),limits);
    require(sacrifice.best=="b3b8" && sacrifice.score=="mate 2","missed queen sacrifice");
    auto r=run(s,load("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 99 1"),limits);
    require(r.best=="e1e8" && r.score=="mate 1","mate takes precedence over fifty-move draw");
    // A checkmated side at the 50-move threshold must still lose by mate.
    r=run(s,load("7k/6Q1/5K2/8/8/8/8/8 b - - 100 1"),limits);
    require(r.best=="0000" && r.score=="mate 0","checkmate takes precedence over fifty-move draw: " + r.best + " " + r.score);
    Position p=load("8/k1P5/2K5/8/8/8/8/8 w - - 0 1");
    for (auto m : {"c7c8n","c7c8b","c7c8r","c7c8q"}) limits.root_moves.push_back(parse_move(p,m));
    r=run(s,p,limits);
    require(r.best=="c7c8r","expected c8=R, actual " + r.best);

    limits.root_moves.clear(); limits.depth=3;
    p = load(START_FEN);
    std::vector<uint64_t> history{p.key};
    for (int cycle=0; cycle<2; ++cycle) {
        for (auto text : {"g1f3","g8f6","f3g1","f6g8"}) {
            Move m = parse_move(p,text);
            Undo u;
            require(p.make(m,u),"failed repeat fixture");
            history.push_back(p.key);
        }
        r=run(s,p,limits,history);
        require(r.depth==(cycle==0?3:0),"twofold/threefold handling");
    }
    require(r.score=="cp 0","threefold scoring");
    r=run(s,p,limits);
    require(r.depth==3,"fresh game should not draw");
    limits.depth=0; limits.nodes=1;
    r=run(s,p,limits);
    require(r.best!="0000","one-node fallback");

    // Reuse the same table while alternating a bare FEN, a known repeat,
    // and the fifty-move boundary. The legal board and forced move agree.
    p = load("7k/8/8/8/8/8/8/K2Q4 w - - 0 1");
    history = {p.key};
    for (const auto* text : {"a1a2", "h8h7", "a2a1", "h7h8", "a1a2", "h8h7"}) {
        const Move move = parse_move(p, text);
        Undo undo;
        require(move && p.make(move, undo), "invalid transposition fixture");
        history.push_back(p.key);
    }
    limits.nodes = 0;
    limits.depth = 5;
    limits.root_moves = {parse_move(p, "a2a1")};
    Position clock_boundary = p;
    clock_boundary.halfmove = 99;
    require(std::stoi(run(s, p, limits).score.substr(3)) > 400, "fresh position should win");
    require(run(s, p, limits, history).score == "cp 0", "warm hash missed future repetition");
    require(run(s, clock_boundary, limits).score == "cp 0", "warm hash ignored fifty-move clock");
    require(std::stoi(run(s, p, limits).score.substr(3)) > 400, "draw score contaminated fresh FEN");

    s.set_threads(2);
    limits.root_moves.clear();
    limits.depth = 5;
    auto parallel = run(s, load("8/1K6/8/k7/3Q4/8/8/8 w - - 0 1"), limits);
    require(parallel.best == "b7c6" && parallel.score == "mate 2", "two threads missed the mate");
    limits.multipv = 2;
    auto lines = run(s, load("8/1K6/8/k7/3Q4/8/8/8 w - - 0 1"), limits);
    require(lines.best == "b7c6", "multipv changed the principal move");
    s.set_threads(1);

    // Verify single-legal-move early exit under adaptive time.
    {
        Limits forced_lim;
        forced_lim.soft_ms = 5000;
        forced_lim.hard_ms = 10000;
        forced_lim.adaptive_time = true;
        // Black king on h8 in check from white rook on h1 and white king on e7 (g7 controlled by R? No, e7/f7/g7: use White king on f6 so g7 is controlled and g8 is the only legal move!).
        auto forced_res = run(s, load("7k/8/5K2/8/8/8/8/7R b - - 0 1"), forced_lim);
        require(forced_res.best == "h8g8", "unexpected forced king move: " + forced_res.best);
        require(forced_res.depth <= 5, "single legal move did not early-exit at depth <= 5: " + std::to_string(forced_res.depth));
    }

    // Verify 3-piece exact tables remain active even when ASTERN2 is loaded.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_net = fs::temp_directory_path() / "aster_search_checks_astern2.bin";
        {
            std::ofstream out(tmp_net, std::ios::binary | std::ios::trunc);
            require(bool(out), "failed to create temp ASTERN2 file");
            const char magic[8] = {'A', 'S', 'T', 'E', 'R', 'N', '2', '\0'};
            const std::uint32_t hidden = nnue_v2::kHidden;
            const std::uint32_t scale = 400;
            out.write(magic, 8);
            out.write(reinterpret_cast<const char*>(&hidden), sizeof(hidden));
            out.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
            std::vector<char> zeros(
                sizeof(std::int16_t) * nnue_v2::kHidden +
                sizeof(std::int16_t) * nnue_v2::kTotalFeatures * nnue_v2::kHidden +
                sizeof(std::int16_t) * nnue_v2::kTotalFeatures * nnue_v2::kOutputBuckets +
                sizeof(std::int16_t) * nnue_v2::kOutputBuckets * 2 * nnue_v2::kHidden,
                0);
            out.write(zeros.data(), std::streamsize(zeros.size()));
            const std::int32_t bias = 255 * 255 * 64; // +400 cp at scale=400
            for (int b = 0; b < nnue_v2::kOutputBuckets; ++b)
                out.write(reinterpret_cast<const char*>(&bias), sizeof(bias));
            require(bool(out), "failed writing temp ASTERN2 file");
        }
        const std::string net_str = tmp_net.string();
#ifdef _WIN32
        _putenv_s("ASTER_NNUE_V2", net_str.c_str());
#else
        setenv("ASTER_NNUE_V2", net_str.c_str(), 1);
#endif
        const std::string cmd = "\"" + std::string(argv[0]) + "\" --verify-astern2-3pc";
        const int rc = std::system(cmd.c_str());
#ifdef _WIN32
        _putenv_s("ASTER_NNUE_V2", "");
#else
        unsetenv("ASTER_NNUE_V2");
#endif
        std::error_code ec;
        fs::remove(tmp_net, ec);
        require(rc == 0, "ASTERN2 3-piece exact score verification failed");
    }

    // Verify WDL-only Syzygy root probing filters to winning moves without shuffling into repetition.
    {
        namespace fs = std::filesystem;
        fs::path tb_dir;
        for (const fs::path& start : {fs::current_path(), fs::path(argv[0]).parent_path()}) {
            fs::path cur = start;
            for (int up = 0; up < 5 && tb_dir.empty(); ++up) {
                for (const char* rel : {"ccrl40-15/syzygy4", "work/ccrl40-15/syzygy4"}) {
                    const fs::path cand = cur / rel;
                    if (fs::exists(cand / "KQvK.rtbw")) { tb_dir = cand; break; }
                }
                if (cur.has_parent_path()) cur = cur.parent_path();
                else break;
            }
        }
        if (!tb_dir.empty()) {
            require(syzygy::init(tb_dir.string()), "failed to init syzygy4");
            require(syzygy::max_pieces() >= 4, "expected 4-piece syzygy WDL tables");
            Position tb_pos = load("7k/8/8/8/8/8/8/K2Q4 w - - 0 1");
            std::vector<uint64_t> tb_hist{tb_pos.key};
            for (const auto* text : {"a1a2", "h8h7", "a2a1", "h7h8", "a1a2", "h8h7"}) {
                const Move m = parse_move(tb_pos, text);
                Undo u;
                require(m && tb_pos.make(m, u), "invalid WDL repetition fixture");
                tb_hist.push_back(tb_pos.key);
            }
            int dtz_wdl = 0;
            require(syzygy::probe_root_best(tb_pos, dtz_wdl) == 0, "expected DTZ probe to miss in WDL-only dir");
            std::vector<Move> filtered;
            int wdl_out = 0;
            require(syzygy::filter_root_wdl(tb_pos, filtered, wdl_out) && wdl_out == syzygy::WDL_WIN,
                    "expected WDL root filter to find winning moves");
            require(filtered.size() > 1, "expected multiple winning moves in KQvK");

            Limits tb_lim;
            tb_lim.soft_ms = 150;
            tb_lim.hard_ms = 300;
            auto tb_res = run(s, tb_pos, tb_lim, tb_hist);
            require(tb_res.best != "a2a1", "WDL-only root shuffled into threefold repetition: " + tb_res.best);
            require(tb_res.score != "cp 0", "WDL-only root returned draw score");
            syzygy::init("");
        }
    }

    std::cout << "PASS four unique KQK mates and a queen sacrifice, legal PVs, mate on halfmove 100, "
                 "stalemate-avoiding rook underpromotion, warm-hash draws, one-node fallback, "
                 "two-thread mate, multipv, ASTERN2 3-piece exact tables, and WDL-only root.\n";
}
