#include "chess.hpp"
#include "nnue_v2.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef _WIN32
#include <process.h>
#endif
#include <string>
#include <vector>

using namespace aster;

namespace {
bool write_fixture(const std::filesystem::path& path, int weight, int count, std::uint32_t scale) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    const char magic[8] = {'A', 'S', 'T', 'E', 'R', 'N', '3', '\0'};
    const std::uint32_t hidden = nnue_v2::kHidden;
    out.write(magic, sizeof(magic));
    out.write(reinterpret_cast<const char*>(&hidden), sizeof(hidden));
    out.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
    std::vector<std::int16_t> ft_b(nnue_v2::kHidden, 255);
    out.write(reinterpret_cast<const char*>(ft_b.data()), std::streamsize(ft_b.size() * sizeof(ft_b[0])));
    std::vector<std::int16_t> ft_w(std::size_t(nnue_v2::kTotalFeatures) * nnue_v2::kHidden, 0);
    out.write(reinterpret_cast<const char*>(ft_w.data()), std::streamsize(ft_w.size() * sizeof(ft_w[0])));
    std::vector<std::int16_t> psqt(std::size_t(nnue_v2::kTotalFeatures) * nnue_v2::kOutputBuckets, 0);
    out.write(reinterpret_cast<const char*>(psqt.data()), std::streamsize(psqt.size() * sizeof(psqt[0])));
    std::vector<std::int16_t> heads(std::size_t(nnue_v2::kOutputBuckets) * 2 * (nnue_v2::kHidden / 2), 0);
    for (int bucket = 0; bucket < nnue_v2::kOutputBuckets; ++bucket)
        for (int i = 0; i < count; ++i)
            heads[std::size_t(bucket) * 2 * (nnue_v2::kHidden / 2) + i] = std::int16_t(weight);
    out.write(reinterpret_cast<const char*>(heads.data()), std::streamsize(heads.size() * sizeof(heads[0])));
    std::vector<std::int32_t> biases(nnue_v2::kOutputBuckets, 0);
    out.write(reinterpret_cast<const char*>(biases.data()), std::streamsize(biases.size() * sizeof(biases[0])));
    return bool(out);
}
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--case") {
#ifdef _WIN32
        _putenv_s("ASTER_NNUE_V2", argv[2]);
#else
        setenv("ASTER_NNUE_V2", argv[2], 1);
#endif
        if (!nnue_v2::available()) { std::cerr << "synthetic ASTERN3 failed to load\n"; return 1; }
        Position pos;
        std::string error;
        if (!pos.set_fen(START_FEN, error)) { std::cerr << error << '\n'; return 1; }
        const int actual = nnue_v2::evaluate_standalone(pos, 32);
        const int expected = std::stoi(argv[3]);
        if (actual != expected) {
            std::cerr << "expected score " << expected << " got " << actual << '\n';
            return 1;
        }
        std::cout << "ASTERN3 synthetic score " << actual << " passed\n";
        return 0;
    }

    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path();
    const struct { const char* name; int weight; int count; int expected; std::uint32_t scale = 400; } cases[] = {
        {"aster_nnue_overflow_129.bin", 129, 1, 806},
        {"aster_nnue_overflow_127x512.bin", 127, 512, 8000},
        {"aster_nnue_zero_scale.bin", 32767, 512, 0, 0},
        {"aster_nnue_max_scale.bin", 32767, 512, 8000, UINT32_MAX},
        {"aster_nnue_max_scale_negative.bin", -32768, 512, -8000, UINT32_MAX},
    };
    for (const auto& test : cases) {
        const fs::path file = base / test.name;
        if (!write_fixture(file, test.weight, test.count, test.scale)) { std::cerr << "failed to write " << file << '\n'; return 1; }
        const std::string exe = fs::absolute(argv[0]).string();
        const std::string path = file.string();
        const std::string expected = std::to_string(test.expected);
#ifdef _WIN32
        const int rc = int(_spawnl(_P_WAIT, exe.c_str(), exe.c_str(), "--case", path.c_str(), expected.c_str(), nullptr));
#else
        const std::string command = "\"" + exe + "\" --case \"" + path + "\" " + expected;
        const int rc = std::system(command.c_str());
#endif
        std::error_code ec;
        fs::remove(file, ec);
        if (rc != 0) return 1;
    }
    return 0;
}
