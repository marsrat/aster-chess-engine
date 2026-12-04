#pragma once

#include <charconv>
#include <string>
#include <string_view>

namespace aster {

#define ASTER_TUNING_PARAMS(X) \
    X(rfp_margin, 67, 35, 130) \
    X(rfp_improving, 40, 0, 100) \
    X(rfp_max_depth, 9, 4, 15) \
    X(razor_base, 165, 70, 300) \
    X(razor_quad, 95, 40, 180) \
    X(nmp_base, 3, 2, 6) \
    X(nmp_div, 3, 2, 7) \
    X(nmp_eval_div, 160, 80, 280) \
    X(probcut_margin, 171, 100, 280) \
    X(probcut_improving, 31, 0, 90) \
    X(futility_base, 95, 40, 220) \
    X(futility_step, 64, 25, 140) \
    X(lmp_base, 3, 1, 8) \
    X(hist_prune_mult, 2201, 1200, 6500) \
    X(see_quiet_quad, 22, 8, 45) \
    X(see_cap_lin, 70, 35, 180) \
    X(qsee_margin, 14, 0, 65) \
    X(qdelta_margin, 150, 50, 300) \
    X(lmr_base_x100, 84, 40, 130) \
    X(lmr_div_x100, 177, 135, 290) \
    X(lmr_nonpv, 378, 0, 1000) \
    X(lmr_not_impr, 774, 0, 1400) \
    X(lmr_cut, 1013, 250, 1700) \
    X(lmr_ttpv, 1027, 250, 1800) \
    X(lmr_hist_div, 10124, 8000, 28000) \
    X(lmr_corr_div, 127, 64, 512) \
    X(hist_bonus_slope, 158, 70, 280) \
    X(hist_bonus_cap, 2111, 1100, 3500) \
    X(hist_malus_slope, 141, 65, 260) \
    X(corr_scale, 128, 64, 256) \
    X(caphist_see_div, 24, 8, 70) \
    X(asp_window, 16, 6, 45) \
    X(tm_share_div, 2, 1, 6) \
    X(tm_stable_step, 9, 2, 17) \
    X(tm_falling_mul, 3, 1, 9) \
    X(tm_40_mid_boost, 115, 95, 140) \
    X(tm_togo_base, 36, 26, 46) \
    X(tm_togo_min, 26, 18, 32) \
    X(tm_inc_num, 6, 3, 8)

struct TuningParams {
#define ASTER_FIELD(name, value, low, high) int name = value;
    ASTER_TUNING_PARAMS(ASTER_FIELD)
#undef ASTER_FIELD
};

struct TuningSpec {
    std::string_view name;
    int TuningParams::* field;
    int low, high;
};

inline constexpr TuningSpec tuning_specs[] = {
#define ASTER_SPEC(name, value, low, high) {#name, &TuningParams::name, low, high},
    ASTER_TUNING_PARAMS(ASTER_SPEC)
#undef ASTER_SPEC
};
#undef ASTER_TUNING_PARAMS

inline constexpr TuningParams default_tuning{};
inline TuningParams active_tuning;
inline bool tuning_active = false;

// Load once before creating a Searcher or starting any worker threads.
inline bool configure_search_tuning(std::string_view options, std::string& error) {
    TuningParams params;
    while (!options.empty()) {
        const auto comma = options.find(',');
        const auto entry = options.substr(0, comma);
        const auto equal = entry.find('=');
        const auto name = entry.substr(0, equal);
        const TuningSpec* spec = nullptr;
        for (const auto& candidate : tuning_specs) {
            if (candidate.name == name) {
                spec = &candidate;
                break;
            }
        }
        if (!spec || equal == std::string_view::npos) {
            error = "invalid search tuning entry '" + std::string(entry) + "'";
            return false;
        }
        int value = 0;
        const char* end = entry.data() + entry.size();
        const auto parsed = std::from_chars(entry.data() + equal + 1, end, value);
        if (parsed.ptr != end || parsed.ec != std::errc{} ||
            value < spec->low || value > spec->high) {
            error = std::string(name) + " must be an integer from " +
                    std::to_string(spec->low) + " to " + std::to_string(spec->high);
            return false;
        }
        params.*(spec->field) = value;
        if (comma == std::string_view::npos) break;
        options.remove_prefix(comma + 1);
        if (options.empty()) {
            error = "missing search tuning entry after comma";
            return false;
        }
    }
    active_tuning = params;
    tuning_active = false;
    for (const auto& spec : tuning_specs)
        tuning_active |= params.*(spec.field) != default_tuning.*(spec.field);
    return true;
}

} // namespace aster
