#include "chess.hpp"
#include "neural_eval.hpp"
#include "nnue_v2.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace aster;

namespace {
struct Fixture {
    const char* fen;
    int score;
};

#include "neural_expected.inc"

int feature_or_die(int value, int expected, const char* name) {
    if (value == expected) return 0;
    std::cerr << name << " expected " << expected << " got " << value << '\n';
    return 1;
}

bool load_fen(Position& pos, const char* fen) {
    std::string error;
    if (pos.set_fen(fen, error)) return true;
    std::cerr << error << '\n';
    return false;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && (std::string(argv[1]) == "--verify-astern3" || std::string(argv[1]) == "--verify-astern4")) {
        const char* label = (std::string(argv[1]) == "--verify-astern4") ? "ASTERN4" : "ASTERN3";
        if (!nnue_v2::available()) {
            std::cerr << label << " failed to load\n";
            return 1;
        }
        auto ctx = std::make_unique<nnue_v2::EvaluatorContext>();
        auto check_seq = [&](const char* start_fen, std::initializer_list<const char*> seq, bool skip_ply1 = false) -> bool {
            Position p;
            if (!load_fen(p, start_fen)) return false;
            nnue_v2::reset_root(*ctx, p);
            int ply = 0;
            const int root_pcs = popcount(p.occ[WHITE] | p.occ[BLACK]);
            if (nnue_v2::evaluate(*ctx, 0, p, root_pcs) != nnue_v2::evaluate_standalone(p, root_pcs)) {
                std::cerr << label << " root mismatch on " << start_fen << '\n';
                return false;
            }
            for (const char* mv : seq) {
                Undo u;
                const Move m = parse_move(p, mv);
                if (!m || !p.make(m, u)) {
                    std::cerr << label << " bad move " << mv << '\n';
                    return false;
                }
                ++ply;
                nnue_v2::push_move(*ctx, ply, p, m, u);
                if (skip_ply1 && ply == 1) continue;
                const int pcs = popcount(p.occ[WHITE] | p.occ[BLACK]);
                const int inc = nnue_v2::evaluate(*ctx, ply, p, pcs);
                const int stdl = nnue_v2::evaluate_standalone(p, pcs);
                if (inc != stdl) {
                    std::cerr << label << " inc=" << inc << " standalone=" << stdl << " after " << mv << '\n';
                    return false;
                }
            }
            return true;
        };
        if (!check_seq("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {"e1g1", "a6e2"}) ||
            !check_seq("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {"e1c1", "h3g2"}, true) ||
            !check_seq("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {"h1f1", "e8g8", "e1d1", "a8b8"}, true) ||
            !check_seq("r3k2r/1pp3p1/8/8/8/8/1PP3P1/R3K2R w KQkq - 0 1", {"h1h8", "e8d7"}) ||
            !check_seq("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", {"e5d6", "e7e6"}) ||
            !check_seq("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7b8n", "e8f7"}))
            return 1;
        Position p_start;
        if (!load_fen(p_start, START_FEN)) return 1;
        if (nnue_v2::evaluate_standalone(p_start, 32) == 0) {
            std::cerr << label << " expected non-zero score for test weights\n";
            return 1;
        }
        return 0;
    }

    if (feature_or_die(halfkp_piece_feature(0, 4, 0, 1, 8), 2824, "white pawn") ||
        feature_or_die(halfkp_piece_feature(1, 60, 0, 1, 8), 3184, "black view of that pawn") ||
        feature_or_die(halfkp_piece_feature(0, 4, 0, 6, 4), -1, "own king") ||
        feature_or_die(halfkp_castle_feature(0, 0), kHalfKpPieceFeatures, "white castle") ||
        feature_or_die(halfkp_castle_feature(1, 2), kHalfKpPieceFeatures, "black castle"))
        return 1;

    if (nnue_v2::available()) {
        auto ctx = std::make_unique<nnue_v2::EvaluatorContext>();
        auto check_seq = [&](const char* start_fen, std::initializer_list<const char*> seq, bool skip_ply1 = false) -> bool {
            Position p;
            if (!load_fen(p, start_fen)) return false;
            nnue_v2::reset_root(*ctx, p);
            int ply = 0;
            const int root_pcs = popcount(p.occ[WHITE] | p.occ[BLACK]);
            if (nnue_v2::evaluate(*ctx, 0, p, root_pcs) != nnue_v2::evaluate_standalone(p, root_pcs)) {
                std::cerr << "nnue_v2 root mismatch on " << start_fen << '\n';
                return false;
            }
            for (const char* mv : seq) {
                Undo u;
                const Move m = parse_move(p, mv);
                if (!m || !p.make(m, u)) {
                    std::cerr << "nnue_v2 bad move " << mv << '\n';
                    return false;
                }
                ++ply;
                nnue_v2::push_move(*ctx, ply, p, m, u);
                if (skip_ply1 && ply == 1) continue;
                const int pcs = popcount(p.occ[WHITE] | p.occ[BLACK]);
                const int inc = nnue_v2::evaluate(*ctx, ply, p, pcs);
                const int stdl = nnue_v2::evaluate_standalone(p, pcs);
                if (inc != stdl) {
                    std::cerr << "nnue_v2 inc=" << inc << " standalone=" << stdl << " after " << mv << '\n';
                    return false;
                }
            }
            return true;
        };
        if (!check_seq("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {"e1g1", "a6e2"}) ||
            !check_seq("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {"e1c1", "h3g2"}, true) ||
            !check_seq("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", {"e5d6", "e7e6"}) ||
            !check_seq("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7b8n", "e8f7"}))
            return 1;
        std::cout << "ASTERN2 incremental + FinnySlot checks passed.\n";
    }

    // Verify ASTERN3 Pairwise-SCReLU loading, incremental parity, and FinnySlot parity.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_v3 = fs::temp_directory_path() / "aster_neural_checks_astern3.bin";
        {
            std::ofstream out(tmp_v3, std::ios::binary | std::ios::trunc);
            if (!out) return 1;
            const char magic[8] = {'A', 'S', 'T', 'E', 'R', 'N', '3', '\0'};
            const std::uint32_t hidden = nnue_v2::kHidden;
            const std::uint32_t scale = 400;
            out.write(magic, 8);
            out.write(reinterpret_cast<const char*>(&hidden), sizeof(hidden));
            out.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
            std::vector<std::int16_t> ft_b(nnue_v2::kHidden, 40);
            out.write(reinterpret_cast<const char*>(ft_b.data()), std::streamsize(ft_b.size() * sizeof(std::int16_t)));
            std::vector<std::int16_t> ft_w(std::size_t(nnue_v2::kTotalFeatures) * nnue_v2::kHidden, 0);
            for (int f = 0; f < nnue_v2::kTotalFeatures; ++f) {
                ft_w[std::size_t(f) * nnue_v2::kHidden + (f % 512)] = std::int16_t((f % 17) - 8);
                ft_w[std::size_t(f) * nnue_v2::kHidden + 512 + ((f * 3) % 512)] = std::int16_t((f % 13) - 6);
            }
            out.write(reinterpret_cast<const char*>(ft_w.data()), std::streamsize(ft_w.size() * sizeof(std::int16_t)));
            std::vector<std::int16_t> psqt(std::size_t(nnue_v2::kTotalFeatures) * nnue_v2::kOutputBuckets, 3);
            out.write(reinterpret_cast<const char*>(psqt.data()), std::streamsize(psqt.size() * sizeof(std::int16_t)));
            std::vector<std::int16_t> heads_pw(nnue_v2::kOutputBuckets * 2 * (nnue_v2::kHidden / 2), 0);
            for (std::size_t i = 0; i < heads_pw.size(); ++i)
                heads_pw[i] = std::int16_t(((i * 7) % 101) - 50);
            out.write(reinterpret_cast<const char*>(heads_pw.data()), std::streamsize(heads_pw.size() * sizeof(std::int16_t)));
            std::vector<std::int32_t> ob(nnue_v2::kOutputBuckets, 10000);
            out.write(reinterpret_cast<const char*>(ob.data()), std::streamsize(ob.size() * sizeof(std::int32_t)));
            if (!out) return 1;
        }
        const std::string pstr = tmp_v3.string();
#ifdef _WIN32
        _putenv_s("ASTER_NNUE_V2", pstr.c_str());
#else
        setenv("ASTER_NNUE_V2", pstr.c_str(), 1);
#endif
        const std::string cmd = "\"" + std::string(argv[0]) + "\" --verify-astern3";
        const int rc = std::system(cmd.c_str());
#ifdef _WIN32
        _putenv_s("ASTER_NNUE_V2", "");
#else
        unsetenv("ASTER_NNUE_V2");
#endif
        std::error_code ec;
        fs::remove(tmp_v3, ec);
        if (rc != 0) {
            std::cerr << "ASTERN3 parity test failed\n";
            return 1;
        }
        std::cout << "ASTERN3 Pairwise-SCReLU incremental + FinnySlot checks passed.\n";
    }

    // Verify ASTERN4 deep cross-perspective sparse AVX2 loading, incremental castling + FinnySlot parity.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_v4 = fs::temp_directory_path() / "aster_neural_checks_astern4.bin";
        {
            std::ofstream out(tmp_v4, std::ios::binary | std::ios::trunc);
            if (!out) return 1;
            const char magic[8] = {'A', 'S', 'T', 'E', 'R', 'N', '4', '\0'};
            const std::uint32_t hdr[4] = {
                nnue_v2::kHidden, nnue_v2::kKingBuckets, nnue_v2::kFeaturesPerBucketV4, 400
            };
            out.write(magic, 8);
            out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            std::vector<std::int16_t> ft_b(nnue_v2::kHidden, 120);
            out.write(reinterpret_cast<const char*>(ft_b.data()), std::streamsize(ft_b.size() * sizeof(std::int16_t)));
            std::vector<std::int16_t> ft_w(std::size_t(nnue_v2::kTotalFeaturesV4) * nnue_v2::kHidden, 0);
            for (int f = 0; f < nnue_v2::kTotalFeaturesV4; ++f) {
                ft_w[std::size_t(f) * nnue_v2::kHidden + (f % 512)] = std::int16_t((f % 17) - 8);
                ft_w[std::size_t(f) * nnue_v2::kHidden + 512 + ((f * 3) % 512)] = std::int16_t((f % 13) - 6);
            }
            out.write(reinterpret_cast<const char*>(ft_w.data()), std::streamsize(ft_w.size() * sizeof(std::int16_t)));
            std::vector<std::int16_t> psqt(std::size_t(nnue_v2::kTotalFeaturesV4) * nnue_v2::kOutputBuckets, 5);
            out.write(reinterpret_cast<const char*>(psqt.data()), std::streamsize(psqt.size() * sizeof(std::int16_t)));

            std::vector<std::int8_t> l1_w(nnue_v2::kOutputBuckets * 256 * 16 * 4, 0);
            for (std::size_t i = 0; i < l1_w.size(); ++i)
                l1_w[i] = std::int8_t(((i * 11) % 61) - 30);
            out.write(reinterpret_cast<const char*>(l1_w.data()), std::streamsize(l1_w.size()));
            std::vector<std::int32_t> l1_b(nnue_v2::kOutputBuckets * 16, 2000);
            out.write(reinterpret_cast<const char*>(l1_b.data()), std::streamsize(l1_b.size() * sizeof(std::int32_t)));

            std::vector<std::int8_t> l2_w(nnue_v2::kOutputBuckets * 32 * 16, 0);
            for (std::size_t i = 0; i < l2_w.size(); ++i)
                l2_w[i] = std::int8_t(((i * 13) % 41) - 20);
            out.write(reinterpret_cast<const char*>(l2_w.data()), std::streamsize(l2_w.size()));
            std::vector<std::int32_t> l2_b(nnue_v2::kOutputBuckets * 32, 1500);
            out.write(reinterpret_cast<const char*>(l2_b.data()), std::streamsize(l2_b.size() * sizeof(std::int32_t)));

            std::vector<std::int16_t> l3_w(nnue_v2::kOutputBuckets * 32, 0);
            for (std::size_t i = 0; i < l3_w.size(); ++i)
                l3_w[i] = std::int16_t(((i * 17) % 51) - 25);
            out.write(reinterpret_cast<const char*>(l3_w.data()), std::streamsize(l3_w.size() * sizeof(std::int16_t)));
            std::vector<std::int32_t> l3_b(nnue_v2::kOutputBuckets, 4000);
            out.write(reinterpret_cast<const char*>(l3_b.data()), std::streamsize(l3_b.size() * sizeof(std::int32_t)));
            if (!out) return 1;
        }
        const std::string pstr = tmp_v4.string();
#ifdef _WIN32
        _putenv_s("ASTER_NNUE_V2", pstr.c_str());
#else
        setenv("ASTER_NNUE_V2", pstr.c_str(), 1);
#endif
        const std::string cmd = "\"" + std::string(argv[0]) + "\" --verify-astern4";
        const int rc = std::system(cmd.c_str());
#ifdef _WIN32
        _putenv_s("ASTER_NNUE_V2", "");
#else
        unsetenv("ASTER_NNUE_V2");
#endif
        std::error_code ec;
        fs::remove(tmp_v4, ec);
        if (rc != 0) {
            std::cerr << "ASTERN4 parity test failed\n";
            return 1;
        }
        std::cout << "ASTERN4 incremental castling + FinnySlot checks passed.\n";
    }

    if (!neural_ready()) {
        std::cout << "HalfKP feature index passed; network file is not loaded yet.\n";
        return 0;
    }

    Position walked;
    if (!load_fen(walked, START_FEN)) return 1;
    const char* moves[] = {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5"};
    for (const char* text : moves) {
        Undo undo;
        const Move move = parse_move(walked, text);
        if (!move || !walked.make(move, undo)) {
            std::cerr << "could not play " << text << '\n';
            return 1;
        }
    }
    const int incremental = evaluate_neural(walked);
    const std::string reached = walked.fen();
    int fresh = 999999;
    std::thread worker([&] {
        Position pos;
        std::string error;
        if (!pos.set_fen(reached, error)) return;
        fresh = evaluate_neural(pos);
        Undo undo;
        const Move move = parse_move(pos, "a7a6");
        if (!move || !pos.make(move, undo)) return;
        pos.unmake(move, undo);
        if (evaluate_neural(pos) != fresh) fresh = 999998;
    });
    worker.join();
    if (fresh != incremental) {
        std::cerr << "incremental " << incremental << " fresh " << fresh << '\n';
        return 1;
    }

    if (!kExactNeural) {
        std::cout << "HalfKP incremental evaluation matches a fresh network. "
                  << "Exact fixtures are not frozen yet.\n";
        return 0;
    }

    for (const Fixture& fixture : kNeuralFixtures) {
        Position pos;
        if (!load_fen(pos, fixture.fen) || evaluate_neural(pos) != fixture.score) {
            std::cerr << fixture.fen << " expected " << fixture.score
                      << " got " << evaluate_neural(pos) << '\n';
            return 1;
        }
    }
    Position start;
    if (!load_fen(start, START_FEN)) return 1;
    Undo undo;
    const Move move = parse_move(start, "e2e4");
    if (!move || !start.make(move, undo) || evaluate_neural(start) != kNeuralFixtures[1].score) {
        std::cerr << "e2e4 score mismatch\n";
        return 1;
    }
    start.unmake(move, undo);
    if (evaluate_neural(start) != kNeuralFixtures[0].score) {
        std::cerr << "unmake score mismatch\n";
        return 1;
    }
    std::cout << "HalfKP integer evaluation matches the training export.\n";
}
