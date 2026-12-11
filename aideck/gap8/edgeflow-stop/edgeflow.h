/* EdgeFlow image-expansion (divergence) estimate - plain C, no OS or hardware dependencies.
 * Same algorithm as ~/crazyflie/aideck/edgeflow.py divergence_banded(): the centre region is cut into
 * EF_NB horizontal bands (each with its own column histogram) and EF_NB vertical bands (each with its
 * own row histogram), local slopes from all of them, 75th percentile. Banding stops an obstacle that
 * covers only part of the view from being diluted by far background (Option B, 2026-12-10).
 * Usage: ef_hist() on every frame, keep the histograms, ef_divergence() between a frame and
 * the one ~0.3 s earlier. */
#ifndef EDGEFLOW_H
#define EDGEFLOW_H
#include <stdint.h>

#define EF_W 324
#define EF_H 244
#define EF_X0 81        /* centre region, same as the laptop version */
#define EF_X1 243
#define EF_Y0 48
#define EF_Y1 141
#define EF_SEARCH 24
#define EF_WIN 6
#define EF_STEP 2
#define EF_LOCAL 40
#define EF_NB 3         /* bands */
#define EF_NX ((EF_X1 - EF_X0) + 2 * (EF_SEARCH + EF_WIN) - 2)   /* 220 */
#define EF_NY ((EF_Y1 - EF_Y0) + 2 * (EF_SEARCH + EF_WIN) - 2)   /* 151 */

typedef struct {
  int32_t hx[EF_NB][EF_NX];
  int32_t hy[EF_NB][EF_NY];
} ef_hist_t;

void ef_hist(const uint8_t *img, ef_hist_t *out);
/* returns 1 and sets *div (1/s) and *nslopes on success, 0 if no estimate */
int ef_divergence(const ef_hist_t *ref, const ef_hist_t *cur, float dt_s, float *div, int *nslopes);
/* same, plus the left and right half of the picture (column-histogram pieces left/right of centre);
   *okL / *okR say whether that side had an estimate */
int ef_divergence_lr(const ef_hist_t *ref, const ef_hist_t *cur, float dt_s, float *div, int *nslopes,
                     float *divL, int *okL, float *divR, int *okR);
/* expansion rate in EF_NSLICE vertical slices across the picture (centres -60..+60 px from the middle,
   20 px apart), max over the bands; ok[i] = 0 where nothing was measured. Call after ef_divergence_lr. */
#define EF_NSLICE 7
void ef_slice_profile(float dt_s, float *prof, int *ok);

/* ---- 8-core version (GAP8 cluster when built with -DEF_CLUSTER; sequential elsewhere, same results) ----
   One call per frame: histograms of img into cur, and if ref != 0 the expansion estimates against ref.
   Same outputs as ef_hist() + ef_divergence_lr() + ef_slice_profile(). */
#define EF_NCORES 8
int ef_cluster_init(void);      /* GAP8: open the cluster once; returns 0 on success (host: no-op) */
int ef_process(const uint8_t *img, ef_hist_t *cur, const ef_hist_t *ref, float dt_s,
               float *div, int *nslopes, float *divL, int *okL, float *divR, int *okR,
               float *prof, int *profOk);
#endif
