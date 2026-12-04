#include "search.hpp"
#include "tuning.hpp"
#include "move_policy.hpp"
#include "syzygy.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace {
using namespace aster;
using Words = std::vector<std::string>;
using Millis = std::int64_t;

const char* simd_tag() {
#if defined(__AVX2__)
    return "AVX2";
#else
    return "SCALAR";
#endif
}

Words split(const std::string& line) {
    std::istringstream stream(line);
    Words words;
    for (std::string word; stream >> word;) words.push_back(word);
    return words;
}

std::string join(const Words& words, std::size_t begin, std::size_t end) {
    std::string result;
    for (auto i = begin; i < end; ++i) {
        if (i != begin) result += ' ';
        result += words[i];
    }
    return result;
}

template<class T>
T number(const std::string& word, T low, T high) {
    T value{};
    const char* end = word.data() + word.size();
    const auto result = std::from_chars(word.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < low || value > high)
        throw std::invalid_argument("number out of range: " + word);
    return value;
}

struct Game {
    Position pos;
    std::vector<uint64_t> history;

    explicit Game(const std::string& fen = START_FEN) {
        std::string error;
        if (!pos.set_fen(fen, error)) throw std::invalid_argument("invalid position: " + error);
        history.push_back(pos.key);
    }

    void play(const std::string& text) {
        const Move move = parse_move(pos, text);
        Undo undo;
        if (!move || !pos.make(move, undo)) throw std::invalid_argument("illegal move: " + text);
        if (!pos.halfmove || pos.rights != undo.rights) history.clear();
        history.push_back(pos.key);
    }
};

Game read_position(const Words& words) {
    const auto it = std::find(words.begin(), words.end(), "moves");
    const auto end = static_cast<std::size_t>(it - words.begin());
    if (end < 2) throw std::invalid_argument("expected startpos or fen");
    const bool start = words[1] == "startpos";
    if ((start && end != 2) || (!start && words[1] != "fen"))
        throw std::invalid_argument("expected startpos or fen");
    Game game(start ? START_FEN : join(words, 2, end));
    for (auto i = end + 1; i < words.size(); ++i) game.play(words[i]);
    return game;
}

Limits read_limits(const Words& args, Position& pos, int overhead) {
    Limits lim;
    Millis remaining[2] = {-1, -1}, increment[2] = {}, fixed = -1;
    int to_go = 24;
    bool has_to_go = false;
    const auto is_move = [](const std::string& w) {
        return (w.size() == 4 || w.size() == 5) && w[0] >= 'a' && w[0] <= 'h'
            && w[1] >= '1' && w[1] <= '8';
    };
    for (std::size_t i = 1; i < args.size(); ++i) {
        const auto& key = args[i];
        if (key == "infinite") { lim.infinite = true; continue; }
        if (key == "searchmoves") {
            while (i + 1 < args.size() && is_move(args[i + 1])) {
                const auto& text = args[++i];
                Move m = parse_move(pos, text);
                if (!m) throw std::invalid_argument("illegal searchmove: " + text);
                lim.root_moves.push_back(m);
            }
            if (lim.root_moves.empty()) throw std::invalid_argument("searchmoves requires a legal move");
            continue;
        }
        if (i + 1 == args.size()) throw std::invalid_argument("missing go value: " + key);
        const auto& value = args[++i];
        if (key == "depth") lim.depth = number(value, 1, 93);
        else if (key == "nodes") lim.nodes = number<uint64_t>(value, 1, UINT64_MAX);
        else if (key == "movestogo") { to_go = number(value, 1, 10000); has_to_go = true; }
        else if (key == "movetime") fixed = number<Millis>(value, 0, INT32_MAX);
        else if (key == "wtime" || key == "btime")
            remaining[key == "wtime" ? WHITE : BLACK] = number<Millis>(value, 0, INT32_MAX);
        else if (key == "winc" || key == "binc")
            increment[key == "winc" ? WHITE : BLACK] = number<Millis>(value, 0, INT32_MAX);
        else if (key == "mate") lim.depth = 2 * number(value, 1, 46);
        else throw std::invalid_argument("unknown go parameter: " + key);
    }
    if (!lim.infinite && fixed >= 0) {
        lim.hard_ms = lim.soft_ms = std::max<Millis>(1, fixed - overhead);
    } else if (!lim.infinite && remaining[pos.side] >= 0) {
        const Millis spendable = std::max<Millis>(1, remaining[pos.side] - overhead);
        const int eff_togo = has_to_go
            ? (to_go + (to_go > 2 ? 1 : 0))
            : std::max(active_tuning.tm_togo_min, active_tuning.tm_togo_base - std::min(pos.fullmove, 20) / 2);
        const int inc_num = has_to_go ? 6 : active_tuning.tm_inc_num;
        Millis target = spendable / eff_togo + inc_num * increment[pos.side] / 8;
        if (has_to_go) {
            if (pos.fullmove >= 10 && pos.fullmove <= 35 && to_go >= 8)
                target = target * active_tuning.tm_40_mid_boost / 100;
            else if (to_go == 1)
                target = std::min(target, spendable * 55 / 100);
            else if (to_go <= 4)
                target = target * (84 + 3 * to_go) / 100;
        }
        lim.soft_ms = std::clamp<Millis>(target, 1, std::max<Millis>(1, spendable * 3 / 4));
        const Millis cap = (has_to_go && to_go <= 1)
            ? std::max<Millis>(1, spendable - std::max<Millis>(10, overhead))
            : std::max<Millis>(1, spendable / std::max(2, std::min(eff_togo, increment[pos.side] > 0 ? 3 : 4)));
        lim.hard_ms = std::min(cap, std::max(lim.soft_ms + 1, lim.soft_ms * 3));
        lim.adaptive_time = !lim.depth && !lim.nodes && lim.root_moves.empty();
    }
    if (!lim.depth && !lim.nodes && lim.hard_ms < 0) lim.infinite = true;
    return lim;
}

std::string run_bench(Searcher& engine, int depth) {
    static constexpr const char* kBenchFens[] = {
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 2 8",
        "4rrk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 11",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/5pk1/6p1/3R4/5P2/4r1P1/6K1/8 w - - 0 40",
        "r2q1rk1/1pp2ppp/p1np1n2/2b1p1B1/4P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "2rr3k/1p3pp1/p2pb2p/4n3/4P3/1PN2N1P/P1P2PP1/2RR2K1 w - - 0 18",
        "r4rk1/1p1qbppp/p1n1p3/3pP3/3P2b1/2NB1N2/PPP1QPPP/R4RK1 w - - 0 12",
        "8/5k2/3p4/2pP2p1/2P3P1/3K4/8/8 w - - 0 50"
    };
    uint64_t total_nodes = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : kBenchFens) {
        engine.clear();
        Game g(fen);
        Limits lim;
        lim.depth = depth;
        std::atomic<bool> s{false};
        uint64_t pos_nodes = 0;
        engine.run(g.pos, g.history, lim, s, [&](const std::string& msg) {
            const auto p = msg.find(" nodes ");
            if (p != std::string::npos)
                pos_nodes = std::strtoull(msg.c_str() + p + 7, nullptr, 10);
        });
        total_nodes += pos_nodes;
    }
    const auto ms = std::max<std::int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count());
    return std::to_string(total_nodes) + " nodes " + std::to_string(total_nodes * 1000 / ms) +
           " nps (" + std::to_string(ms) + " ms)";
}

class Uci {
    Game game;
    Searcher engine;
    int overhead = 20;
    int multipv = 1;
    std::atomic<bool> stop{false};
    std::mutex output;
    std::thread worker;
    bool unbounded = false;

    void emit(const std::string& line) {
        std::lock_guard<std::mutex> guard(output);
        std::cout << line << std::endl;
    }
    void finish(bool interrupt = true) {
        if (!worker.joinable()) return;
        if (interrupt) stop.store(true, std::memory_order_relaxed);
        worker.join();
    }
    void configure(const Words& args) {
        if (args.size() < 3 || args[1] != "name") return;
        const auto it = std::find(args.begin() + 2, args.end(), "value");
        const auto name = join(args, 2, it - args.begin());
        if (name == "Clear Hash") { finish(); engine.clear(); return; }
        if (it == args.end() || std::next(it) == args.end()) return;
        if (name == "Hash") { finish(); engine.resize_hash(number(*(it+1), 1, 8192)); }
        if (name == "Threads") { finish(); engine.set_threads(number(*(it+1), 1, 16)); }
        if (name == "MultiPV") { finish(); multipv = number(*(it+1), 1, 8); }
        if (name == "Move Overhead") overhead = number(*(it+1), 0, 5000);
        if (name == "SyzygyPath") {
            finish();
            const std::string val = join(args, std::size_t(it - args.begin() + 1), args.size());
            syzygy::init(val == "<empty>" ? std::string{} : val);
        }
        if (name == "SyzygyProbeDepth") {
            finish();
            syzygy::set_probe_depth(number(*(it + 1), 1, 100));
        }
    }
public:
    ~Uci() { finish(); }
    void loop() {
        std::string line;
        while (std::getline(std::cin, line)) {
            const Words words = split(line);
            if (words.empty()) continue;
            const auto& cmd = words[0];
            try {
                if (cmd == "quit") { finish(); return; }
                if (cmd == "uci") {
                    emit("id name Aster 1.5");
                    emit("id author OpenAI");
                    emit("option name Hash type spin default 32 min 1 max 8192");
                    emit("option name Threads type spin default 1 min 1 max 16");
                    emit("option name MultiPV type spin default 1 min 1 max 8");
                    emit("option name Clear Hash type button");
                    emit("option name Move Overhead type spin default 20 min 0 max 5000");
                    emit("option name SyzygyPath type string default <empty>");
                    emit("option name SyzygyProbeDepth type spin default 1 min 1 max 100");
                    emit(std::string("info string simd ") + simd_tag());
                    emit("uciok");
                } else if (cmd == "isready") emit("readyok");
                else if (cmd == "setoption") configure(words);
                else if (cmd == "stop") finish();
                else if (cmd == "ucinewgame") { finish(); engine.clear(); game = Game{}; }
                else if (cmd == "position") { finish(); game = read_position(words); }
                else if (cmd == "go") {
                    const auto started = std::chrono::steady_clock::now();
                    finish();
                    Limits lim = read_limits(words, game.pos, overhead);
                    lim.multipv = multipv;
                    lim.started = started;
                    unbounded = lim.infinite && !lim.depth && !lim.nodes;
                    stop.store(false, std::memory_order_relaxed);
                    worker = std::thread([this, lim = std::move(lim)] {
                        engine.run(game.pos, game.history, lim, stop,
                                   [this](const std::string& msg) { emit(msg); });
                    });
                } else if (cmd == "d") emit("info string fen " + game.pos.fen());
                else if (cmd == "eval") emit("info string static evaluation " + std::to_string(evaluate(game.pos)) + " cp");
                else if (cmd == "bench") {
                    finish();
                    const int depth = words.size() > 1 ? number(words[1], 1, 20) : 10;
                    emit(std::string("info string simd ") + simd_tag());
                    emit("info string bench " + run_bench(engine, depth));
                }
            } catch (const std::exception& e) {
                emit(std::string("info string ") + e.what());
            }
        }
        finish(unbounded);
    }
};

void show_board(const Position& p) {
    for (int rank = 7; rank >= 0; --rank) {
        std::cout << (rank + 1) << "  ";
        for (int file = 0; file < 8; ++file)
            std::cout << ".PNBRQKpnbrqk"[p.board[rank*8 + file]] << ' ';
        std::cout << '\n';
    }
    std::cout << "   a b c d e f g h\n";
}

void play(Side human) {
    Game game;
    Searcher engine;
    std::atomic<bool> stop{false};
    Limits limits;
    limits.soft_ms = 750;
    limits.hard_ms = 1500;
    std::cout << "Aster | Enter moves like e2e4 or e7e8q. Type quit to leave.\n";
    for (;;) {
        show_board(game.pos);
        MoveList list;
        game.pos.generate(list);
        bool has_move = false;
        for (int i = 0; i < list.count && !has_move; ++i) {
            Undo undo;
            if (game.pos.make(list.moves[i], undo)) {
                game.pos.unmake(list.moves[i], undo);
                has_move = true;
            }
        }
        if (!has_move) {
            std::cout << (game.pos.in_check() ? "Checkmate." : "Stalemate.") << '\n';
            return;
        }
        if (game.pos.insufficient() || game.pos.halfmove >= 100 ||
            std::count(game.history.begin(), game.history.end(), game.pos.key) >= 3) {
            std::cout << "Draw.\n";
            return;
        }
        std::string text;
        if (game.pos.side == human) {
            std::cout << "Your move> " << std::flush;
            if (!std::getline(std::cin, text) || text == "quit") return;
        } else {
            engine.run(game.pos, game.history, limits, stop, [&](const std::string& msg) {
                if (msg.rfind("bestmove ", 0) == 0) text = msg.substr(9);
            });
            std::cout << "Aster plays " << text << '\n';
        }
        try { game.play(text); }
        catch (const std::invalid_argument& e) {
            if (game.pos.side != human) throw;
            std::cout << e.what() << '\n';
        }
    }
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

} // namespace

int main(int argc, char** argv) {
    try {
        const char* tuning_options = std::getenv("ASTER_SEARCH_TUNING");
        int argi = 1;
        while (argi < argc) {
            const std::string opt = argv[argi];
            if (opt == "--no-policy") { set_env_var("ASTER_MOVE_POLICY", ""); ++argi; }
            else if (opt.rfind("--tune=", 0) == 0) {
                tuning_options = argv[argi++] + 7;
            }
            else if (opt == "--tune-defaults") {
                for (const auto& spec : tuning_specs)
                    std::cout << spec.name << ' ' << default_tuning.*(spec.field)
                              << ' ' << spec.low << ' ' << spec.high << '\n';
                return 0;
            }
            else if (opt.rfind("--eval=", 0) == 0) {
                const char* ev = opt.c_str() + 7;
                char hdr[8]{};
                std::ifstream f(ev, std::ios::binary);
                const std::string_view magic(hdr, sizeof(hdr));
                const bool is_v2 = f.read(hdr, sizeof(hdr)) &&
                    (magic == std::string_view("ASTERN2\0", 8) ||
                     magic == std::string_view("ASTERN3\0", 8) ||
                     magic == std::string_view("ASTERN4\0", 8));
                if (is_v2) {
                    set_env_var("ASTER_NNUE_V2", ev);
                    set_env_var("ASTER_BUCKET_NETWORK", "");
                } else {
                    set_env_var("ASTER_BUCKET_NETWORK", ev);
                    set_env_var("ASTER_NNUE_V2", "");
                }
                ++argi;
            }
            else if (opt.rfind("--scale=", 0) == 0) { set_env_var("ASTER_NNUE_SCALE", opt.c_str() + 8); ++argi; }
            else if (opt.rfind("--syzygy=", 0) == 0) { set_env_var("ASTER_SYZYGY_PATH", opt.c_str() + 9); ++argi; }
            else if (opt.rfind("--policy=", 0) == 0) { set_env_var("ASTER_MOVE_POLICY", opt.c_str() + 9); ++argi; }
            else break;
        }
        std::string tuning_error;
        if (tuning_options && !configure_search_tuning(tuning_options, tuning_error))
            throw std::invalid_argument(tuning_error);
        const char* env_b = std::getenv("ASTER_BUCKET_NETWORK");
        const char* env_v2 = std::getenv("ASTER_NNUE_V2");
        if ((!env_b || !*env_b) && (!env_v2 || !*env_v2) && argc > 0 && argv[0]) {
            std::error_code ec;
            auto exe_dir = std::filesystem::path(argv[0]).parent_path();
            if (exe_dir.empty()) exe_dir = ".";
            const auto adj_v3 = exe_dir / "nnue_v3.bin";
            const auto adj_v2 = exe_dir / "nnue_v2.bin";
            const auto adj_b = exe_dir / "bucket.bin";
            if (std::filesystem::exists(adj_v3, ec))
                set_env_var("ASTER_NNUE_V2", adj_v3.string().c_str());
            else if (std::filesystem::exists(adj_v2, ec))
                set_env_var("ASTER_NNUE_V2", adj_v2.string().c_str());
            else if (std::filesystem::exists(adj_b, ec))
                set_env_var("ASTER_BUCKET_NETWORK", adj_b.string().c_str());
        }
        aster::quiet_policy_available();
        if (argi >= argc) { Uci{}.loop(); return 0; }
        const std::string cmd = argv[argi];
        if (cmd == "play" && (argi + 1 == argc || (argi + 2 == argc && std::string(argv[argi + 1]) == "black"))) {
            play(argi + 2 == argc ? BLACK : WHITE);
            return 0;
        }
        if (cmd == "bench") {
            const int depth = argi + 1 < argc ? number(std::string(argv[argi + 1]), 1, 20) : 10;
            Searcher engine;
            std::cout << "info string simd " << simd_tag() << '\n';
            std::cout << run_bench(engine, depth) << '\n';
            return 0;
        }
        if ((cmd == "perft" || cmd == "analyse") && argi + 1 < argc) {
            const int depth = number(std::string(argv[argi + 1]), cmd == "perft" ? 0 : 1, cmd == "perft" ? 12 : 93);
            const Words args(argv + argi + 2, argv + argc);
            Game game(args.empty() ? START_FEN : join(args, 0, args.size()));
            if (cmd == "perft") std::cout << perft(game.pos, depth) << '\n';
            else {
                Limits limits;
                limits.depth = depth;
                std::atomic<bool> stop{false};
                Searcher{}.run(game.pos, game.history, limits, stop,
                    [](const std::string& msg) { std::cout << msg << std::endl; });
            }
            return 0;
        }
        std::cout << "Aster 1.4 chess engine\n"
                     "aster                      UCI protocol on standard input/output\n"
                     "aster play [black]         Play a terminal game\n"
                     "aster analyse DEPTH [FEN]  Search a position\n"
                     "aster perft DEPTH [FEN]    Count legal move sequences\n"
                     "--tune=name=value,...      Override search and time-management parameters\n"
                     "--tune-defaults            Print parameter defaults and valid ranges\n";
        return cmd == "--help" || cmd == "-h" ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "Aster: " << e.what() << '\n';
        return 1;
    }
}
