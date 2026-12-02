/**
 * @file    fuzz_target_dem_sparse_blossom.c
 * @brief   Surface: Stim DEM parser/serializer, Union-Find, Dense/Sparse/Correlated
 *          MWPM decoders, and Sparse-Blossom engine (`src/qec/stim_dem.h`,
 *          `src/qec/mwpm_decoder.h`, `src/qec/sparse_blossom.h`).
 */

#include "fuzz_common.h"

#include "qec/stim_dem.h"
#include "qec/mwpm_decoder.h"
#include "qec/sparse_blossom.h"
#include "qec/dem_graph.h"

#include <stdlib.h>
#include <string.h>

static void run_mwpm_and_free(moonlab_mwpm_decoder_t *dec,
                              size_t ndet, size_t nobs, size_t nshots,
                              int mode, const uint8_t *det,
                              uint8_t *obs_out, double *wt_out)
{
    if (!dec) return;
    (void)moonlab_mwpm_decoder_set_weight_mode(dec, mode);
    (void)moonlab_mwpm_decode_batch_weights(dec, det, nshots, 1, obs_out, wt_out);
    moonlab_mwpm_decoder_free(dec);
}

static void fuzz_raw_dem(const uint8_t *data, size_t size)
{
    char *text = (char *)malloc(size + 1u);
    if (!text) return;
    if (size > 0u) memcpy(text, data, size);
    text[size] = '\0';

    moonlab_stim_error_t err;
    memset(&err, 0, sizeof(err));
    moonlab_dem_t *dem = moonlab_dem_parse(text, &err);
    free(text);
    if (!dem) return;

    char *ser = moonlab_dem_to_text(dem);
    moonlab_stim_text_free(ser);

    size_t ndet  = moonlab_dem_num_detectors(dem);
    size_t nobs  = moonlab_dem_num_observables(dem);
    size_t nedge = moonlab_dem_num_edges(dem);
    size_t ncorr = moonlab_dem_num_correlations(dem);
    (void)moonlab_dem_num_hyperedges(dem);
    (void)moonlab_dem_num_detectorless(dem);

    double coords[4] = {0};
    if (ndet > 0u) (void)moonlab_dem_detector_coords(dem, 0u, coords, 4u);

    if (ndet > 0u && ndet <= 128u && nedge > 0u && nedge <= 512u && nobs <= 64u) {
        moonlab_uf_decoder_t *uf = moonlab_dem_make_uf_decoder(dem, ncorr > 0u ? 1 : 0);
        moonlab_uf_decoder_free(uf);

        uint32_t *ea   = (uint32_t *)calloc(nedge, sizeof(uint32_t));
        uint32_t *eb   = (uint32_t *)calloc(nedge, sizeof(uint32_t));
        double   *ewt  = (double *)calloc(nedge, sizeof(double));
        uint64_t *eobs = (uint64_t *)calloc(nedge, sizeof(uint64_t));
        double   *ep   = (double *)calloc(nedge, sizeof(double));
        uint32_t *ca   = ncorr ? (uint32_t *)calloc(ncorr, sizeof(uint32_t)) : NULL;
        uint32_t *cb   = ncorr ? (uint32_t *)calloc(ncorr, sizeof(uint32_t)) : NULL;
        double   *cjp  = ncorr ? (double *)calloc(ncorr, sizeof(double)) : NULL;

        size_t nshots = 2u;
        size_t obs_alloc = (nobs ? nobs : 1u) * nshots;
        uint8_t *det    = (uint8_t *)calloc(ndet * nshots, 1u);
        uint8_t *obs_o  = (uint8_t *)calloc(obs_alloc, 1u);
        double  *wt_o   = (double *)calloc(nshots, sizeof(double));

        if (ea && eb && ewt && eobs && ep && det && obs_o && wt_o) {
            if (moonlab_dem_edges(dem, ea, eb, ewt, eobs, ep, nedge) >= 0) {
                det[0] = 1u;
                if (ndet > 1u) det[1u * nshots + 1u] = 1u;

                run_mwpm_and_free(
                    moonlab_mwpm_decoder_new(ndet, nobs, ea, eb, ewt, eobs, nedge),
                    ndet, nobs, nshots, MOONLAB_MWPM_MODE_DEGENERACY, det, obs_o, wt_o);
                run_mwpm_and_free(
                    moonlab_mwpm_decoder_new_sparse(ndet, nobs, ea, eb, ewt, eobs, nedge),
                    ndet, nobs, nshots, MOONLAB_MWPM_MODE_PLAIN, det, obs_o, wt_o);

                if (ncorr > 0u && ncorr <= 512u && ca && cb && cjp &&
                    moonlab_dem_correlations(dem, ca, cb, cjp, ncorr) >= 0) {
                    run_mwpm_and_free(
                        moonlab_mwpm_decoder_new_correlated(
                            ndet, nobs, ea, eb, ewt, eobs, nedge, ep, ca, cb, cjp, ncorr),
                        ndet, nobs, nshots, MOONLAB_MWPM_MODE_DEGENERACY, det, obs_o, wt_o);
                }
            }
        }
        free(ea); free(eb); free(ewt); free(eobs); free(ep);
        free(ca); free(cb); free(cjp);
        free(det); free(obs_o); free(wt_o);
    }

    moonlab_dem_free(dem);
}

static void fuzz_structured_edges(const uint8_t **p, const uint8_t *end)
{
    size_t ndet  = 1u + (size_t)(fuzz_u8(p, end) % 32u);
    size_t nedge = 1u + (size_t)(fuzz_u8(p, end) % 64u);
    size_t nobs  = 1u + (size_t)(fuzz_u8(p, end) % 8u);
    size_t nshots = 1u + (size_t)(fuzz_u8(p, end) % 8u);
    uint8_t flags = fuzz_u8(p, end);

    uint32_t ea[64], eb[64];
    double   ewt[64], ep[64];
    uint64_t eobs[64];
    uint64_t obs_mask = (nobs == 64u) ? ~0ULL : ((1ULL << nobs) - 1ULL);

    for (size_t e = 0; e < nedge; e++) {
        uint32_t a = (uint32_t)(fuzz_u8(p, end) % ndet);
        uint8_t b_sel = fuzz_u8(p, end);
        uint32_t b;
        if ((b_sel % 4u) == 0u || ndet == 1u) {
            b = MOONLAB_MWPM_BOUNDARY;
        } else {
            b = (uint32_t)(b_sel % ndet);
            if (b == a) b = (uint32_t)((a + 1u) % ndet);
        }
        ea[e]   = a;
        eb[e]   = b;
        ep[e]   = 0.01 + ((double)(fuzz_u8(p, end) % 24u) * 0.01); /* 0.01..0.24 */
        ewt[e]  = 0.2 + ((double)(fuzz_u8(p, end) % 50u) * 0.1);
        eobs[e] = (uint64_t)fuzz_u8(p, end) & obs_mask;
    }

    size_t ncorr = (nedge >= 2u) ? (size_t)(fuzz_u8(p, end) % 5u) : 0u;
    uint32_t ca[4] = {0}, cb[4] = {0};
    double cjp[4] = {0};
    for (size_t k = 0; k < ncorr; k++) {
        ca[k] = (uint32_t)(fuzz_u8(p, end) % nedge);
        cb[k] = (uint32_t)((ca[k] + 1u + (fuzz_u8(p, end) % (nedge - 1u))) % nedge);
        double minp = ep[ca[k]] < ep[cb[k]] ? ep[ca[k]] : ep[cb[k]];
        cjp[k] = 0.25 * minp;
    }

    uint8_t *det   = (uint8_t *)calloc(ndet * nshots, 1u);
    uint8_t *obs_o = (uint8_t *)calloc(nobs * nshots, 1u);
    double  *wt_o  = (double *)calloc(nshots, sizeof(double));
    if (det && obs_o && wt_o) {
        for (size_t i = 0; i < ndet * nshots; i++) {
            det[i] = (fuzz_u8(p, end) % 5u == 0u) ? 1u : 0u;
        }

        int wmode = (flags & 1u) ? MOONLAB_MWPM_MODE_PLAIN : MOONLAB_MWPM_MODE_DEGENERACY;
        run_mwpm_and_free(
            moonlab_mwpm_decoder_new(ndet, nobs, ea, eb, ewt, eobs, nedge),
            ndet, nobs, nshots, wmode, det, obs_o, wt_o);
        run_mwpm_and_free(
            moonlab_mwpm_decoder_new_sparse(ndet, nobs, ea, eb, ewt, eobs, nedge),
            ndet, nobs, nshots, wmode, det, obs_o, wt_o);
        run_mwpm_and_free(
            moonlab_mwpm_decoder_new_correlated(
                ndet, nobs, ea, eb, ewt, eobs, nedge, ep, ca, cb, cjp, ncorr),
            ndet, nobs, nshots, wmode, det, obs_o, wt_o);
        run_mwpm_and_free(
            moonlab_mwpm_decoder_new_sparse_correlated(
                ndet, nobs, ea, eb, ewt, eobs, nedge, ep, ca, cb, cjp, ncorr),
            ndet, nobs, nshots, wmode, det, obs_o, wt_o);
    }
    free(det);
    free(obs_o);
    free(wt_o);

    /* Direct Sparse-Blossom engine path (distinct defects < ndet). */
    moonlab_dem_graph dg;
    memset(&dg, 0, sizeof(dg));
    if (moonlab_dem_graph_build(&dg, ndet, nobs, ea, eb, ewt, eobs, nedge,
                                ep, ca, cb, cjp, ncorr) == 0) {
        moonlab_sb_graph sbg;
        memset(&sbg, 0, sizeof(sbg));
        if (moonlab_sb_graph_init(&sbg, &dg) == 0) {
            moonlab_sb_engine *eng = moonlab_sb_engine_new(&sbg);
            if (eng) {
                uint32_t defects[32];
                uint8_t used[32] = {0};
                size_t ndef = 0u;
                size_t target_ndef = (size_t)(fuzz_u8(p, end) % (ndet + 1u));
                for (size_t i = 0; i < target_ndef; i++) {
                    uint32_t d = (uint32_t)(fuzz_u8(p, end) % ndet);
                    if (!used[d]) {
                        used[d] = 1u;
                        defects[ndef++] = d;
                    }
                }
                uint64_t obs_res = 0;
                double wt_res = 0.0;
                uint32_t pairs[64] = {0};
                size_t npairs = 0u;
                (void)moonlab_sb_decode_matches(eng, defects, ndef, &obs_res, &wt_res, pairs, &npairs);
                moonlab_sb_engine_free(eng);
            }
            moonlab_sb_graph_free(&sbg);
        }
        moonlab_dem_graph_free(&dg);
    }

    /* Direct edge-list -> DEM text round-trip. */
    moonlab_stim_error_t err;
    memset(&err, 0, sizeof(err));
    char *dem_txt = moonlab_dem_text_from_edges(
        ndet, nobs, ea, eb, ep, eobs, nedge, ca, cb, cjp, ncorr, &err);
    if (dem_txt) {
        moonlab_dem_t *reparsed = moonlab_dem_parse(dem_txt, &err);
        moonlab_dem_free(reparsed);
        moonlab_stim_text_free(dem_txt);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    uint8_t mode = fuzz_u8(&p, end);
    if ((mode & 1u) == 0u) {
        /* Raw DEM text mode: pass remainder (or full buffer if text starts at byte 0). */
        if (size > 0u && (data[0] == 'e' || data[0] == 'd' || data[0] == 'r' ||
                          data[0] == 's' || data[0] == 'l' || data[0] == '#')) {
            fuzz_raw_dem(data, size);
        } else {
            fuzz_raw_dem(p, (size_t)(end - p));
        }
    } else {
        fuzz_structured_edges(&p, end);
    }
    return 0;
}
