/** @file moonlab_anneal_export.c Stable ABI 0.8.0 / 0.9.0 annealing one-shots. */

#include "moonlab_export.h"
#include "../algorithms/quantum_annealing.h"

#include <stdlib.h>
#include <string.h>

static void fill_summary(const moonlab_anneal_result_t *result,
                         moonlab_anneal_summary_v1 *out)
{
    memset(out, 0, sizeof(*out));
    out->effective_seed = moonlab_anneal_result_effective_seed(result);
    out->best_bitstring = moonlab_anneal_result_best_bitstring(result);
    out->most_likely_bitstring = moonlab_anneal_result_most_likely_bitstring(result);
    out->ground_bitstring = moonlab_anneal_result_ground_bitstring(result);
    out->ground_degeneracy = moonlab_anneal_result_ground_degeneracy(result);
    out->best_energy = moonlab_anneal_result_best_energy(result);
    out->ground_energy = moonlab_anneal_result_ground_energy(result);
    out->expected_energy = moonlab_anneal_result_expected_energy(result);
    out->success_probability = moonlab_anneal_result_success_probability(result);
    out->residual_energy = moonlab_anneal_result_residual_energy(result);
    out->problem_gap = moonlab_anneal_result_problem_gap(result);
    out->final_norm = moonlab_anneal_result_final_norm(result);
}

static moonlab_anneal_config_t stable_config(double total_time,
                                              size_t num_steps,
                                              size_t num_samples,
                                              uint64_t seed,
                                              int schedule,
                                              double driver_strength,
                                              double problem_strength,
                                              int second_order)
{
    moonlab_anneal_config_t config = moonlab_anneal_config_default();
    config.total_time = total_time;
    config.num_steps = num_steps;
    config.num_samples = num_samples;
    config.seed = seed;
    config.schedule = (moonlab_anneal_schedule_t)schedule;
    config.driver_strength = driver_strength;
    config.problem_strength = problem_strength;
    config.second_order = second_order;
    return config;
}

static int copy_samples(const moonlab_anneal_result_t *result,
                        size_t count, uint64_t *samples_out,
                        double *energies_out)
{
    if (!samples_out && !energies_out) return MOONLAB_ANNEAL_OK;
    for (size_t i = 0; i < count; i++) {
        int rc = moonlab_anneal_result_sample(
            result, i,
            samples_out ? &samples_out[i] : NULL,
            energies_out ? &energies_out[i] : NULL);
        if (rc != MOONLAB_ANNEAL_OK) return rc;
    }
    return MOONLAB_ANNEAL_OK;
}

int moonlab_anneal_ising_v1(size_t n, const double *h, const double *J,
                            double offset, double total_time,
                            size_t num_steps, size_t num_samples,
                            uint64_t seed, int schedule,
                            double driver_strength, double problem_strength,
                            int second_order,
                            moonlab_anneal_summary_v1 *summary_out,
                            uint64_t *samples_out, double *sample_energies_out)
{
    if (!summary_out) return MOONLAB_ANNEAL_BAD_ARG;
    memset(summary_out, 0, sizeof(*summary_out));
    moonlab_anneal_config_t config = stable_config(
        total_time, num_steps, num_samples, seed, schedule,
        driver_strength, problem_strength, second_order);
    moonlab_anneal_result_t *result = NULL;
    int rc = moonlab_quantum_anneal_ising(
        n, h, J, offset, &config, &result);
    if (rc == MOONLAB_ANNEAL_OK) {
        fill_summary(result, summary_out);
        rc = copy_samples(result, num_samples, samples_out, sample_energies_out);
    }
    moonlab_anneal_result_free(result);
    return rc;
}

int moonlab_anneal_qubo_v1(size_t n, const double *Q, double offset,
                           double total_time, size_t num_steps,
                           size_t num_samples, uint64_t seed, int schedule,
                           double driver_strength, double problem_strength,
                           int second_order,
                           moonlab_anneal_summary_v1 *summary_out,
                           uint64_t *samples_out, double *sample_energies_out)
{
    if (!summary_out) return MOONLAB_ANNEAL_BAD_ARG;
    memset(summary_out, 0, sizeof(*summary_out));
    moonlab_anneal_config_t config = stable_config(
        total_time, num_steps, num_samples, seed, schedule,
        driver_strength, problem_strength, second_order);
    moonlab_anneal_result_t *result = NULL;
    int rc = moonlab_quantum_anneal_qubo(
        n, Q, offset, &config, &result);
    if (rc == MOONLAB_ANNEAL_OK) {
        fill_summary(result, summary_out);
        rc = copy_samples(result, num_samples, samples_out, sample_energies_out);
    }
    moonlab_anneal_result_free(result);
    return rc;
}

void moonlab_anneal_options_v2_default(moonlab_anneal_options_v2 *out)
{
    if (!out) return;
    moonlab_anneal_config_t def = moonlab_anneal_config_default();
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->api_version = 2u;
    out->total_time = def.total_time;
    out->num_steps = def.num_steps;
    out->num_samples = def.num_samples;
    out->seed = def.seed;
    out->schedule = (int)def.schedule;
    out->driver_strength = def.driver_strength;
    out->problem_strength = def.problem_strength;
    out->second_order = def.second_order;
    out->reverse_s_target = def.reverse_s_target;
    out->reverse_hold_fraction = def.reverse_hold_fraction;
}

static int build_config_v2(const moonlab_anneal_options_v2 *options,
                           moonlab_anneal_config_t *config_out,
                           moonlab_anneal_schedule_point_t **knots_copy_out)
{
    *knots_copy_out = NULL;
    if (!options) {
        *config_out = moonlab_anneal_config_default();
        return MOONLAB_ANNEAL_OK;
    }
    if (options->struct_size != sizeof(moonlab_anneal_options_v2) ||
        options->api_version != 2u) {
        return MOONLAB_ANNEAL_BAD_ARG;
    }
    moonlab_anneal_config_t cfg = moonlab_anneal_config_default();
    cfg.total_time = options->total_time;
    cfg.num_steps = options->num_steps;
    cfg.num_samples = options->num_samples;
    cfg.seed = options->seed;
    cfg.schedule = (moonlab_anneal_schedule_t)options->schedule;
    cfg.driver_strength = options->driver_strength;
    cfg.problem_strength = options->problem_strength;
    cfg.second_order = options->second_order;
    cfg.reverse_anneal = options->reverse_anneal;
    cfg.initial_bitstring = options->initial_bitstring;
    cfg.reverse_s_target = options->reverse_s_target;
    cfg.reverse_hold_fraction = options->reverse_hold_fraction;
    cfg.anneal_offsets = options->anneal_offsets;

    if (options->num_schedule_knots > 0) {
        if (!options->schedule_knots) return MOONLAB_ANNEAL_BAD_ARG;
        moonlab_anneal_schedule_point_t *pts = (moonlab_anneal_schedule_point_t *)malloc(
            options->num_schedule_knots * sizeof(*pts));
        if (!pts) return MOONLAB_ANNEAL_OOM;
        for (size_t i = 0; i < options->num_schedule_knots; i++) {
            pts[i].t = options->schedule_knots[i].t;
            pts[i].s = options->schedule_knots[i].s;
        }
        cfg.schedule_points = pts;
        cfg.num_schedule_points = options->num_schedule_knots;
        *knots_copy_out = pts;
    }
    *config_out = cfg;
    return MOONLAB_ANNEAL_OK;
}

int moonlab_anneal_ising_v2(size_t n, const double *h, const double *J,
                            double offset,
                            const moonlab_anneal_options_v2 *options,
                            moonlab_anneal_summary_v1 *summary_out,
                            uint64_t *samples_out, double *sample_energies_out)
{
    if (!summary_out) return MOONLAB_ANNEAL_BAD_ARG;
    memset(summary_out, 0, sizeof(*summary_out));
    moonlab_anneal_config_t config;
    moonlab_anneal_schedule_point_t *knots = NULL;
    int rc = build_config_v2(options, &config, &knots);
    if (rc != MOONLAB_ANNEAL_OK) return rc;

    moonlab_anneal_result_t *result = NULL;
    rc = moonlab_quantum_anneal_ising(n, h, J, offset, &config, &result);
    if (rc == MOONLAB_ANNEAL_OK) {
        fill_summary(result, summary_out);
        rc = copy_samples(result, config.num_samples, samples_out, sample_energies_out);
    }
    moonlab_anneal_result_free(result);
    free(knots);
    return rc;
}

int moonlab_anneal_qubo_v2(size_t n, const double *Q, double offset,
                           const moonlab_anneal_options_v2 *options,
                           moonlab_anneal_summary_v1 *summary_out,
                           uint64_t *samples_out, double *sample_energies_out)
{
    if (!summary_out) return MOONLAB_ANNEAL_BAD_ARG;
    memset(summary_out, 0, sizeof(*summary_out));
    moonlab_anneal_config_t config;
    moonlab_anneal_schedule_point_t *knots = NULL;
    int rc = build_config_v2(options, &config, &knots);
    if (rc != MOONLAB_ANNEAL_OK) return rc;

    moonlab_anneal_result_t *result = NULL;
    rc = moonlab_quantum_anneal_qubo(n, Q, offset, &config, &result);
    if (rc == MOONLAB_ANNEAL_OK) {
        fill_summary(result, summary_out);
        rc = copy_samples(result, config.num_samples, samples_out, sample_energies_out);
    }
    moonlab_anneal_result_free(result);
    free(knots);
    return rc;
}
