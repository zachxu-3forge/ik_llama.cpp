#include "spec-tuner.h"

#include "ggml.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <random>

int spec_tuner_coord::find_nearest_arm(float value) const {
    int idx = 0;
    float best_dist = 1e30f;
    for (int i = 0; i < (int)arms.size(); i++) {
        float dist = std::fabs(arms[i].value - value);
        if (dist < best_dist) {
            best_dist = dist;
            idx       = i;
        }
    }
    return idx;
}

int spec_tuner_coord::select_epsilon_greedy(double epsilon) const {
    static thread_local std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> coin(0.0, 1.0);

    if (coin(rng) < epsilon) {
        std::uniform_int_distribution<int> dist(0, (int)arms.size() - 1);
        return dist(rng);
    }
    return best_idx;
}

void spec_tuner_coord::update(double reward) {
    auto & arm = arms[current_idx];
    arm.N += 1;
    arm.Q += (reward - arm.Q) / arm.N;

    double best_Q = -1e30;
    for (int i = 0; i < (int)arms.size(); i++) {
        if (arms[i].N > 0 && arms[i].Q > best_Q) {
            best_Q   = arms[i].Q;
            best_idx = i;
        }
    }
}

void spec_tuner_coord::reset_scores() {
    for (auto & arm : arms) {
        arm.Q = 0.0;
        arm.N = 0;
    }
    current_idx = user_idx;
    best_idx    = user_idx;
}

void spec_tuner_coord::build_grid_float(float lo, float hi, int n_points, float user_value) {
    arms.clear();
    for (int i = 0; i < n_points; i++) {
        float v = lo + (hi - lo) * i / std::max(1, n_points - 1);
        arms.push_back({v, 0.0, 0});
    }
    bool found = false;
    for (auto & a : arms) {
        if (std::fabs(a.value - user_value) < 1e-6f) { found = true; break; }
    }
    if (!found) {
        arms.push_back({user_value, 0.0, 0});
        std::sort(arms.begin(), arms.end(), [](const spec_tuner_arm & a, const spec_tuner_arm & b) {
            return a.value < b.value;
        });
    }
}

void spec_tuner_coord::build_grid_int(int lo, int hi, int step, int user_value) {
    arms.clear();
    for (int v = lo; v <= hi; v += step) {
        arms.push_back({(float)v, 0.0, 0});
    }
    if (arms.empty() || (int)arms.back().value != hi) {
        arms.push_back({(float)hi, 0.0, 0});
    }
    bool found = false;
    for (auto & a : arms) {
        if ((int)a.value == user_value) { found = true; break; }
    }
    if (!found && user_value >= lo && user_value <= hi) {
        arms.push_back({(float)user_value, 0.0, 0});
        std::sort(arms.begin(), arms.end(), [](const spec_tuner_arm & a, const spec_tuner_arm & b) {
            return a.value < b.value;
        });
    }
}

void spec_tuner::reset_exploration() {
    n_resets++;
    LOG_DBG("Autotune task change detected (n_low=%d) - resetting tuner (reset #%d)\n", n_low, n_resets);
    for (auto & coord : coords) {
        coord.reset_scores();
    }
    adapt_ms.assign(adapt_ms.size(), 0.0);
    adapt_n.assign(adapt_n.size(), 0);
    adapt_cnt.assign(adapt_cnt.size(), 0);
    adapt_hist.clear();
    adapt_steps = 0;
    adapt_best_depth = configured_n_max;
    dflash_quarantined.assign(dflash_quarantined.size(), false);
    dflash_probe_cursor = 0;
    dflash_last_exploratory = false;
    dflash_last_recovery_probe = false;
    if (has_dflash_target_only_arm() && !coords.empty() && !coords[0].arms.empty()) {
        coords[0].current_idx = dflash_adaptive ? coords[0].find_nearest_arm((float) configured_n_max) : 0;
        coords[0].best_idx    = dflash_adaptive ? coords[0].find_nearest_arm((float) configured_n_max) : 0;
    }
    n_low = 0;
    cooldown = cooldown_max;
    step_ema = 0.0;
    n_calls = 0;
}

void spec_tuner::write_best(common_params_speculative & params) const {
    for (const auto & coord : coords) {
        float val = coord.arms[coord.best_idx].value;
        if      (coord.name == "n_max") {
            params.n_max = (spec_type == COMMON_SPECULATIVE_TYPE_DFLASH && (int32_t)val == 0)
                ? configured_n_max
                : (int32_t)val;
        }
        else if (coord.name == "p_min")                params.p_min                = val;
        else if (coord.name == "n_min")                params.n_min                = (int32_t)val;
        else if (coord.name == "ngram_size_n")         params.ngram_size_n         = (uint16_t)val;
        else if (coord.name == "ngram_size_m")         params.ngram_size_m         = (uint16_t)val;
        else if (coord.name == "ngram_min_hits")       params.ngram_min_hits       = (uint16_t)val;
        else if (coord.name == "suffix_min_match_len") params.suffix_min_match_len = (int32_t)val;
    }
}

void spec_tuner::init(common_speculative_type type, const common_params_speculative & user_params, const llama_model * model_tgt) {
    enabled    = true;
    spec_type  = type;
    configured_n_max = std::max(1, (int) user_params.n_max);
    dflash_quarantined.clear();
    dflash_probe_cursor = 0;
    dflash_last_exploratory = false;
    dflash_last_recovery_probe = false;
    n_target_only_selections = 0;
    n_dflash_selections = 0;
    n_exploratory_selections = 0;
    n_quarantines = 0;
    n_recovery_probes = 0;
    coords.clear();
    dflash_adaptive = false;
    if (type == COMMON_SPECULATIVE_TYPE_DFLASH) {
        const char * e_adapt = getenv("LLAMA_SPEC_ADAPT");
        dflash_adaptive = !(e_adapt && atoi(e_adapt) == 0);
        auto env_d = [](const char * name, double def) {
            const char * e = getenv(name);
            return e ? atof(e) : def;
        };
        auto env_i = [](const char * name, int def) {
            const char * e = getenv(name);
            return e ? atoi(e) : def;
        };
        adapt_kappa   = env_d("LLAMA_SPEC_ADAPT_KAPPA", 0.18);
        adapt_window  = std::max(1, env_i("LLAMA_SPEC_ADAPT_W", 48));
        adapt_min     = env_i("LLAMA_SPEC_ADAPT_MIN", 0);
        adapt_hyst    = env_d("LLAMA_SPEC_ADAPT_HYST", 0.02);
        adapt_explore = env_i("LLAMA_SPEC_ADAPT_EXPLORE", 16);
        adapt_anchor  = env_i("LLAMA_SPEC_ADAPT_ANCHOR", 1);
        adapt_log     = env_i("LLAMA_SPEC_ADAPT_LOG", 0);
        adapt_ms.assign((size_t) configured_n_max + 1, 0.0);
        adapt_n.assign((size_t) configured_n_max + 1, 0);
        adapt_cnt.assign((size_t) configured_n_max + 1, 0);
        adapt_hist.clear();
        adapt_steps = 0;
        adapt_best_depth = configured_n_max;
        if (dflash_adaptive) {
            LOG_DBG("Autotune DFlash adaptive model: kappa=%.2f window=%d min=%d hyst=%.2f explore=%d anchor=%d\n",
                    adapt_kappa, adapt_window, std::max(0, adapt_min), adapt_hyst, adapt_explore, adapt_anchor);
        }
    }
    n_calls    = 0;
    n_requests = 0;
    ema_tps    = 0.0;
    step_ema   = 0.0;
    n_low      = 0;
    cooldown   = 0;
    n_resets   = 0;
    t_tuner_us = 0;
    last_n_drafted = 0;

    // all types get n_max
    // For simplicity we will create a fixed grid of possible values
    {
        spec_tuner_coord coord;
        coord.name = "n_max";
        const bool recurrent_target = model_tgt != nullptr && llama_model_has_recurrent(model_tgt);
        int hi = type == COMMON_SPECULATIVE_TYPE_DFLASH
            ? configured_n_max
            : (recurrent_target ? std::max(1, (int) user_params.n_max)
                                 : std::max(16, (int) user_params.n_max));
        const int lo = type == COMMON_SPECULATIVE_TYPE_DFLASH ? 0 : 1;
        coord.build_grid_int(lo, hi, 1, user_params.n_max);
        coords.push_back(std::move(coord));
    }

    if (type == COMMON_SPECULATIVE_TYPE_DFLASH) {
        dflash_quarantined.assign(coords[0].arms.size(), false);
    }

    if (type == COMMON_SPECULATIVE_TYPE_DRAFT) {
        {
            spec_tuner_coord coord;
            coord.name = "p_min";
            coord.build_grid_float(0.0f, 0.95f, 11, user_params.p_min);
            coords.push_back(std::move(coord));
        }
        {
            spec_tuner_coord coord;
            coord.name = "n_min";
            coord.build_grid_int(0, 6, 1, user_params.n_min);
            coords.push_back(std::move(coord));
        }
    }

    if (type == COMMON_SPECULATIVE_TYPE_SUFFIX) {
        {
            spec_tuner_coord coord;
            coord.name = "p_min";
            coord.build_grid_float(0.0f, 0.95f, 11, user_params.p_min);
            coords.push_back(std::move(coord));
        }
        {
            spec_tuner_coord coord;
            coord.name = "suffix_min_match_len";
            coord.build_grid_int(1, 12, 1, user_params.suffix_min_match_len);
            coords.push_back(std::move(coord));
        }
    }

    // Ngram can change only n_max/n_min per call
    if (type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD) {
        {
            spec_tuner_coord coord;
            coord.name = "n_min";
            int hi = std::max(0, std::min(4, (int)user_params.n_max - 1));
            coord.build_grid_int(0, hi, 1, user_params.n_min);
            coords.push_back(std::move(coord));
        }
    }

    for (auto & coord : coords) {
        float user_val = 0.0f;
        if      (coord.name == "n_max")                user_val = (float)user_params.n_max;
        else if (coord.name == "p_min")                user_val = user_params.p_min;
        else if (coord.name == "n_min")                user_val = (float)user_params.n_min;
        else if (coord.name == "ngram_size_n")         user_val = (float)user_params.ngram_size_n;
        else if (coord.name == "ngram_size_m")         user_val = (float)user_params.ngram_size_m;
        else if (coord.name == "ngram_min_hits")       user_val = (float)user_params.ngram_min_hits;
        else if (coord.name == "suffix_min_match_len") user_val = (float)user_params.suffix_min_match_len;

        coord.user_idx    = coord.find_nearest_arm(user_val);
        coord.best_idx    = 0;
        coord.current_idx = 0;
    }

    LOG_DBG("Autotune ε-greedy (ε=%.2f) per-draft-call, reward=per-step TPS\n", epsilon);
    for (const auto & coord : coords) {
        std::ostringstream oss;
        oss << "  " << coord.name << ": [";
        for (size_t i = 0; i < coord.arms.size(); i++) {
            if (i > 0) oss << ", ";
            oss << coord.arms[i].value;
        }
        oss << "] (user=" << coord.arms[coord.user_idx].value << ")";
        LOG_DBG("%s\n", oss.str().c_str());
    }
}

int spec_tuner::select_dflash_arm(spec_tuner_coord & coord) {
    dflash_last_exploratory = false;
    dflash_last_recovery_probe = false;

    if (dflash_quarantined.size() != coord.arms.size()) {
        dflash_quarantined.assign(coord.arms.size(), false);
    }

    for (int i = 0; i < (int) coord.arms.size(); ++i) {
        if (coord.arms[i].N < dflash_min_samples_per_arm) {
            dflash_last_exploratory = true;
            return i;
        }
    }

    if (dflash_recovery_probe_interval > 0 && n_calls > 0 &&
            n_calls % dflash_recovery_probe_interval == 0) {
        for (int offset = 0; offset < (int) coord.arms.size(); ++offset) {
            const int i = (dflash_probe_cursor + offset) % (int) coord.arms.size();
            if (dflash_quarantined[i]) {
                dflash_probe_cursor = (i + 1) % (int) coord.arms.size();
                dflash_last_exploratory = true;
                dflash_last_recovery_probe = true;
                n_recovery_probes++;
                return i;
            }
        }
    }

    int best_idx = -1;
    for (int i = 0; i < (int) coord.arms.size(); ++i) {
        if (dflash_quarantined[i]) {
            continue;
        }
        if (best_idx < 0 || coord.arms[i].Q > coord.arms[best_idx].Q) {
            best_idx = i;
        }
    }
    if (best_idx < 0) {
        best_idx = 0;
    }
    coord.best_idx = best_idx;
    return best_idx;
}

int spec_tuner::select_dflash_adaptive(spec_tuner_coord & coord) {
    const int dmax = std::max(0, configured_n_max);
    dflash_last_exploratory = false;
    dflash_last_recovery_probe = false;

    if ((int) adapt_ms.size() < dmax + 1) {
        adapt_ms.resize((size_t) dmax + 1, 0.0);
        adapt_n.resize((size_t) dmax + 1, 0);
        adapt_cnt.resize((size_t) dmax + 1, 0);
    }
    const int dmin = std::max(0, std::min(adapt_min, dmax));
    adapt_steps++;

    // q[i] = smoothed P(draft token i+1 accepted | at least i+1 drafted)
    std::vector<double> q((size_t) dmax, 0.6);
    for (int i = 0; i < dmax; ++i) {
        double acc = 1.2;
        double tri = 2.0;
        for (const auto & h : adapt_hist) {
            if ((int) h.first > i) {
                tri += 1.0;
                if ((int) h.second > i) {
                    acc += 1.0;
                }
            }
        }
        q[(size_t) i] = acc / tri;
    }

    // Expected tokens per step for depth d: 1 + sum_i P(accept position i+1).
    std::vector<double> E((size_t) dmax + 1, 1.0);
    for (int d = 1; d <= dmax; ++d) {
        E[(size_t) d] = E[(size_t) d - 1] + q[(size_t) d - 1];
    }

    int ref = -1;
    for (int d = 0; d <= dmax; ++d) {
        if (adapt_n[(size_t) d] > 0 && (ref < 0 || adapt_n[(size_t) d] > adapt_n[(size_t) ref])) {
            ref = d;
        }
    }

    std::vector<double> T((size_t) dmax + 1, 0.0);
    std::vector<double> V((size_t) dmax + 1, 0.0);
    for (int d = 0; d <= dmax; ++d) {
        if (adapt_n[(size_t) d] > 0) {
            T[(size_t) d] = adapt_ms[(size_t) d];
        } else if (ref >= 0) {
            T[(size_t) d] = adapt_ms[(size_t) ref] * (1.0 + adapt_kappa * d) / (1.0 + adapt_kappa * ref);
        } else {
            T[(size_t) d] = 1.0 + adapt_kappa * d;
        }
        V[(size_t) d] = E[(size_t) d] / std::max(T[(size_t) d], 1e-9);
    }

    int best = dmin;
    double bestv = -1.0;
    if (adapt_anchor) {
        best = dmax;
        bestv = V[(size_t) dmax];
        for (int d = dmin; d < dmax; ++d) {
            // keep the configured max depth unless a shallower depth has enough cost
            // samples and observed step reward to clearly beat it
            if (adapt_n[(size_t) d] >= 3 && coord.arms[(size_t) d].N >= 3 && coord.arms[(size_t) dmax].N >= 3 &&
                    coord.arms[(size_t) d].Q > coord.arms[(size_t) dmax].Q * (1.0 + adapt_hyst) &&
                    V[(size_t) d] > V[(size_t) dmax] * (1.0 + adapt_hyst) && V[(size_t) d] > bestv) {
                bestv = V[(size_t) d];
                best = d;
            }
        }
    } else {
        for (int d = dmin; d <= dmax; ++d) {
            if (bestv < 0.0 || V[(size_t) d] > bestv * (1.0 + adapt_hyst)) {
                bestv = V[(size_t) d];
                best = d;
            }
        }
    }
    adapt_best_depth = best;
    coord.best_idx = coord.find_nearest_arm((float) adapt_best_depth);

    int chosen = best;
    bool exploratory = false;
    if (adapt_explore > 0) {
        if (chosen == dmax) {
            // at the anchor only the shallower neighbour is useful; probe it sooner
            const int period = std::max(1, adapt_explore / 2);
            if (adapt_steps % period == 0 && chosen - 1 >= dmin) {
                chosen--;
                exploratory = true;
            }
        } else if (adapt_steps % adapt_explore == adapt_explore / 2 && chosen + 1 <= dmax) {
            chosen++;
            exploratory = true;
        } else if (adapt_steps % adapt_explore == 0 && chosen - 1 >= dmin) {
            chosen--;
            exploratory = true;
        }
    }
    dflash_last_exploratory = exploratory;
    adapt_cnt[(size_t) chosen]++;

    return coord.find_nearest_arm((float) chosen);
}

void spec_tuner::update_dflash_quarantine() {
    if (!has_dflash_target_only_arm() || coords.empty() || coords[0].arms.empty()) {
        return;
    }

    auto & coord = coords[0];
    if (dflash_quarantined.size() != coord.arms.size()) {
        dflash_quarantined.assign(coord.arms.size(), false);
    }

    const int zero_idx = coord.find_nearest_arm(0.0f);
    const auto & zero = coord.arms[zero_idx];
    if (zero.N < 3 || zero.Q <= 0.0) {
        return;
    }

    for (int i = 0; i < (int) coord.arms.size(); ++i) {
        if (i == zero_idx) {
            continue;
        }
        const bool should_quarantine = coord.arms[i].N >= 3 &&
            coord.arms[i].Q < zero.Q * dflash_quarantine_ratio;
        if (should_quarantine && !dflash_quarantined[i]) {
            n_quarantines++;
        }
        dflash_quarantined[i] = should_quarantine;
    }

    int best_idx = -1;
    for (int i = 0; i < (int) coord.arms.size(); ++i) {
        if (dflash_quarantined[i]) {
            continue;
        }
        if (best_idx < 0 || coord.arms[i].Q > coord.arms[best_idx].Q) {
            best_idx = i;
        }
    }
    if (best_idx >= 0) {
        coord.best_idx = best_idx;
    }
}

void spec_tuner::propose(common_params_speculative & params) {
    int64_t t_start = ggml_time_us();

    // always select fresh arm for every draft call
    for (auto & coord : coords) {
        if (has_dflash_target_only_arm() && coord.name == "n_max") {
            coord.current_idx = use_adaptive_dflash() ? select_dflash_adaptive(coord) : select_dflash_arm(coord);
            if ((int) coord.arms[coord.current_idx].value == 0) {
                n_target_only_selections++;
            } else {
                n_dflash_selections++;
            }
            if (dflash_last_exploratory) {
                n_exploratory_selections++;
            }
        } else {
            coord.current_idx = coord.select_epsilon_greedy(epsilon);
        }

        float val = coord.arms[coord.current_idx].value;
        if      (coord.name == "n_max")                params.n_max                = (int32_t)val;
        else if (coord.name == "p_min")                params.p_min                = val;
        else if (coord.name == "n_min")                params.n_min                = (int32_t)val;
        else if (coord.name == "ngram_size_n")         params.ngram_size_n         = (uint16_t)val;
        else if (coord.name == "ngram_size_m")         params.ngram_size_m         = (uint16_t)val;
        else if (coord.name == "ngram_min_hits")       params.ngram_min_hits       = (uint16_t)val;
        else if (coord.name == "suffix_min_match_len") params.suffix_min_match_len = (int32_t)val;
    }

    enforce_constraints(params);
    t_tuner_us += (ggml_time_us() - t_start);
}

void spec_tuner::enforce_constraints(common_params_speculative & params) {
    if (params.n_min < 0)    params.n_min = 0;
    const int min_n_max = has_dflash_target_only_arm() ? 0 : 1;
    if (params.n_max < min_n_max) params.n_max = min_n_max;
    if (params.n_min > params.n_max) params.n_min = params.n_max;

    if (params.p_min < 0.0f)  params.p_min = 0.0f;
    if (params.p_min > 0.95f) params.p_min = 0.95f;

    if (params.ngram_size_n < 1)   params.ngram_size_n = 1;
    if (params.ngram_size_m < 1)   params.ngram_size_m = 1;
    if (params.ngram_min_hits < 1) params.ngram_min_hits = 1;
}

void spec_tuner::accept_feedback(int n_accepted, int n_drafted, double step_tps) {
    int64_t t_start = ggml_time_us();
    n_calls++;

    // per-step TPS as reward: captures draft cost, verification cost, and acceptance benefit
    double reward = step_tps;

    for (auto & coord : coords) {
        coord.update(reward);
    }

    if (use_adaptive_dflash() && !coords.empty()) {
        if ((int) adapt_ms.size() < configured_n_max + 1) {
            adapt_ms.resize((size_t) configured_n_max + 1, 0.0);
            adapt_n.resize((size_t) configured_n_max + 1, 0);
            adapt_cnt.resize((size_t) configured_n_max + 1, 0);
        }
        const int d = std::max(0, std::min(n_drafted, configured_n_max));
        if (step_tps > 0.0) {
            const double ms = (n_accepted + 1.0) * 1000.0 / step_tps;
            adapt_ms[(size_t) d] = adapt_n[(size_t) d] == 0 ? ms : 0.8 * adapt_ms[(size_t) d] + 0.2 * ms;
        }
        adapt_n[(size_t) d]++;
        if (n_drafted > 0) {
            adapt_hist.emplace_back((uint8_t) std::min(n_drafted, 255), (uint8_t) std::min(n_accepted, 255));
            if ((int) adapt_hist.size() > adapt_window) {
                adapt_hist.erase(adapt_hist.begin());
            }
        }
        coords[0].best_idx = coords[0].find_nearest_arm((float) adapt_best_depth);
    } else {
        update_dflash_quarantine();
    }

    if (cooldown > 0) {
        cooldown--;
        if (step_ema <= 0.0) {
            step_ema = step_tps;
        } else {
            step_ema = step_ema_alpha * step_tps + (1.0 - step_ema_alpha) * step_ema;
        }
    } else if (step_ema <= 0.0) {
        step_ema = step_tps;
    } else {
        if (step_tps < step_ema * (1.0 - step_drop_pct)) {
            n_low++;
            if (n_low >= reset_after) {
                reset_exploration();
                t_tuner_us += (ggml_time_us() - t_start);
                return;
            }
        } else {
            n_low = 0;
        }
        step_ema = step_ema_alpha * step_tps + (1.0 - step_ema_alpha) * step_ema;
    }

    if (n_calls <= 5 || (n_calls % log_every == 0)) {
        std::ostringstream oss;
        oss << "Autotune call=" << n_calls
            << " n_drafted=" << n_drafted
            << " n_accepted=" << n_accepted
            << " step_tps=" << std::fixed << std::setprecision(1) << step_tps
            << " ema=" << std::fixed << std::setprecision(1) << step_ema;
        if (has_dflash_target_only_arm()) {
            oss << " configured_n_max=" << configured_n_max;
        }
        for (const auto & coord : coords) {
            bool is_int = (coord.name != "p_min");
            oss << " " << coord.name << "=";
            if (is_int) oss << (int)coord.arms[coord.current_idx].value;
            else oss << std::fixed << std::setprecision(2) << coord.arms[coord.current_idx].value;
            if (coord.name == "n_max" && spec_type == COMMON_SPECULATIVE_TYPE_DFLASH) {
                oss << "(target_only=" << ((int) coord.arms[coord.current_idx].value == 0 ? "true" : "false") << ")";
            }
            oss << "→best=";
            if (is_int) oss << (int)coord.arms[coord.best_idx].value;
            else oss << std::fixed << std::setprecision(2) << coord.arms[coord.best_idx].value;
            oss << "(Q=" << std::fixed << std::setprecision(1) << coord.arms[coord.best_idx].Q
                << ",N=" << coord.arms[coord.best_idx].N << ")";
        }
        LOG_DBG("%s\n", oss.str().c_str());
    }

    t_tuner_us += (ggml_time_us() - t_start);
}

void spec_tuner::end_of_request(double slot_tps, int n_past, common_params_speculative & active_params) {
    int64_t t_start = ggml_time_us();
    n_requests++;

    GGML_UNUSED(n_past);

    if (ema_tps <= 0.0) {
        ema_tps = slot_tps;
    } else {
        ema_tps = ema_alpha * slot_tps + (1.0 - ema_alpha) * ema_tps;
    }

    write_best(active_params);
    enforce_constraints(active_params);

    t_tuner_us += (ggml_time_us() - t_start);
    print_best();
}

void spec_tuner::print_best() const {
    {
        std::ostringstream oss;
        oss << "Autotune req=" << n_requests
            << " calls=" << n_calls
            << " tps=" << std::fixed << std::setprecision(2) << ema_tps;

        if (n_resets > 0) oss << " resets=" << n_resets;
        if (n_low > 0)    oss << " n_low=" << n_low;
        if (use_adaptive_dflash()) {
            oss << " adaptive_best=" << adapt_best_depth;
        }
        if (has_dflash_target_only_arm()) {
            oss << " configured_n_max=" << configured_n_max
                << " target_only=" << n_target_only_selections
                << " dflash=" << n_dflash_selections
                << " exploratory=" << n_exploratory_selections
                << " quarantines=" << n_quarantines
                << " probes=" << n_recovery_probes;
        }

        oss << " best:";
        for (const auto & coord : coords) {
            bool is_int = (coord.name != "p_min");
            oss << " " << coord.name << "=";
            if (is_int) oss << (int) coord.arms[coord.best_idx].value;
            else oss << std::fixed << std::setprecision(2) << coord.arms[coord.best_idx].value;
            oss << "(Q=" << std::fixed << std::setprecision(2) << coord.arms[coord.best_idx].Q
                << ",N=" << coord.arms[coord.best_idx].N << ")";
        }

        if (!coords.empty()) {
            oss << " | n_max arms:";
            for (size_t arm_idx = 0; arm_idx < coords[0].arms.size(); ++arm_idx) {
                const auto & arm = coords[0].arms[arm_idx];
                const bool quarantined = has_dflash_target_only_arm() && arm_idx < dflash_quarantined.size()
                    ? dflash_quarantined[arm_idx]
                    : false;
                oss << " " << (int)arm.value << "(Q=" << std::fixed << std::setprecision(2) << arm.Q
                    << ",N=" << arm.N << ",quarantined=" << (quarantined ? "true" : "false") << ")";
            }
        }

        oss << " tuner=" << std::fixed << std::setprecision(3) << t_tuner_us / 1000.0 << "ms";
        if (has_dflash_target_only_arm()) {
            LOG_INF("%s\n", oss.str().c_str());
        } else {
            LOG_DBG("%s\n", oss.str().c_str());
        }
    }

    {
        std::ostringstream oss;
        oss << "Autotune reuse: --spec-type " << common_speculative_type_to_str(spec_type);
        bool first_kv = true;
        for (const auto & coord : coords) {
            bool is_int = (coord.name != "p_min");
            oss << (first_kv ? ':' : ',') << coord.name << '=';
            first_kv = false;

            int reuse_value = is_int ? (int) coord.arms[coord.best_idx].value : 0;
            if (coord.name == "n_max" && spec_type == COMMON_SPECULATIVE_TYPE_DFLASH && reuse_value == 0) {
                reuse_value = configured_n_max;
            }
            if (is_int) oss << reuse_value;
            else oss << std::fixed << std::setprecision(2) << coord.arms[coord.best_idx].value;
        }
        LOG_INF("%s\n", oss.str().c_str());
    }
}
