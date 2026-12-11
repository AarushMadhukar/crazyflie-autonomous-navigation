#include "edgeflow.h"

#define NPOS_MAX 128
#define NSLOPE_MAX 64

static inline int32_t iabs(int32_t v) { return v < 0 ? -v : v; }

static int band_edge(int i, int n) { return (int)((double)i * n / EF_NB); }   /* = numpy linspace().astype(int) */

void ef_hist(const uint8_t *img, ef_hist_t *out)
{
  /* columns: image cols (X0-30 .. X1+30), horizontal central difference, summed over the rows of each band */
  const int cx0 = EF_X0 - EF_SEARCH - EF_WIN;
  const int nrows = EF_Y1 - EF_Y0;
  for (int b = 0; b < EF_NB; b++) {
    for (int j = 0; j < EF_NX; j++) out->hx[b][j] = 0;
    for (int y = EF_Y0 + band_edge(b, nrows); y < EF_Y0 + band_edge(b + 1, nrows); y++) {
      const uint8_t *row = img + y * EF_W + cx0;
      for (int j = 0; j < EF_NX; j++) out->hx[b][j] += iabs((int32_t)row[j + 2] - (int32_t)row[j]);
    }
  }
  /* rows: image rows (Y0-30 .. Y1+30), vertical central difference, summed over the cols of each band */
  const int ry0 = EF_Y0 - EF_SEARCH - EF_WIN;
  const int ncols = EF_X1 - EF_X0;
  for (int i = 0; i < EF_NY; i++) {
    const uint8_t *a = img + (ry0 + i) * EF_W;
    const uint8_t *bb = img + (ry0 + i + 2) * EF_W;
    for (int b = 0; b < EF_NB; b++) {
      int32_t s = 0;
      for (int x = EF_X0 + band_edge(b, ncols); x < EF_X0 + band_edge(b + 1, ncols); x++)
        s += iabs((int32_t)bb[x] - (int32_t)a[x]);
      out->hy[b][i] = s;
    }
  }
}

/* median of n ints (n <= 2*EF_SEARCH+1) by insertion sort on a copy */
static float median_i(const int32_t *v, int n)
{
  static int32_t t[2 * EF_SEARCH + 1];
  for (int i = 0; i < n; i++) {
    int32_t x = v[i]; int k = i;
    while (k > 0 && t[k - 1] > x) { t[k] = t[k - 1]; k--; }
    t[k] = x;
  }
  return (n & 1) ? (float)t[n / 2] : 0.5f * ((float)t[n / 2 - 1] + (float)t[n / 2]);
}

static float median_f(float *t, int n)   /* sorts t in place */
{
  for (int i = 1; i < n; i++) {
    float x = t[i]; int k = i;
    while (k > 0 && t[k - 1] > x) { t[k] = t[k - 1]; k--; }
    t[k] = x;
  }
  return (n & 1) ? t[n / 2] : 0.5f * (t[n / 2 - 1] + t[n / 2]);
}

/* matched shift at positions across one histogram pair; returns count */
static int shifts(const int32_t *prev, const int32_t *cur, int n, float *pos, float *sh, float *conf)
{
  const float c = n / 2.0f;
  int m = 0;
  static int32_t sad[2 * EF_SEARCH + 1];
  for (int p = EF_SEARCH + EF_WIN; p < n - EF_SEARCH - EF_WIN && m < NPOS_MAX; p += EF_STEP) {
    const int32_t *ref = prev + p - EF_WIN;
    int32_t mn = ref[0], mx = ref[0];
    for (int k = 1; k <= 2 * EF_WIN; k++) { if (ref[k] < mn) mn = ref[k]; if (ref[k] > mx) mx = ref[k]; }
    if (mx == mn) continue;
    int best = 0;
    for (int d = -EF_SEARCH; d <= EF_SEARCH; d++) {
      const int32_t *cc = cur + p + d - EF_WIN;
      int32_t s = 0;
      for (int k = 0; k <= 2 * EF_WIN; k++) s += iabs(cc[k] - ref[k]);
      sad[d + EF_SEARCH] = s;
      if (s < sad[best]) best = d + EF_SEARCH;
    }
    float frac = 0.0f;
    if (best > 0 && best < 2 * EF_SEARCH) {
      float den = (float)sad[best - 1] - 2.0f * sad[best] + (float)sad[best + 1];
      if (den > 0) frac = 0.5f * ((float)sad[best - 1] - (float)sad[best + 1]) / den;
    }
    float med = median_i(sad, 2 * EF_SEARCH + 1);
    pos[m] = p - c;
    sh[m] = (float)(best - EF_SEARCH) + frac;
    conf[m] = (med - (float)sad[best]) / (med + 1e-9f);
    m++;
  }
  return m;
}

/* least-squares slope of shift vs position over points with conf > 0.3, one outlier pass (as Python) */
static int fit_slope(const float *pos, const float *sh, const float *conf, int n, float lo, float hi, float *slope)
{
  /* static, not on the stack: the GAP8 task stack is small */
  static float x[NPOS_MAX], y[NPOS_MAX], r[NPOS_MAX], rr[NPOS_MAX];
  int m = 0;
  for (int i = 0; i < n; i++)
    if (conf[i] > 0.3f && pos[i] >= lo && pos[i] < hi) { x[m] = pos[i]; y[m] = sh[i]; m++; }
  if (m < 6) return 0;
  float a = 0, b = 0;
  for (int it = 0; it < 2; it++) {
    float sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < m; i++) { sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]; }
    float den = m * sxx - sx * sx;
    if (den <= 0) return 0;
    b = (m * sxy - sx * sy) / den;
    a = (sy - b * sx) / m;
    for (int i = 0; i < m; i++) { float e = y[i] - (a + b * x[i]); r[i] = e < 0 ? -e : e; }
    for (int i = 0; i < m; i++) rr[i] = r[i];
    float lim = 2.5f * median_f(rr, m);
    if (lim < 1.0f) lim = 1.0f;
    int k = 0;
    for (int i = 0; i < m; i++) if (r[i] < lim) k++;
    if (k == m || k < 6) break;
    k = 0;
    for (int i = 0; i < m; i++) if (r[i] < lim) { x[k] = x[i]; y[k] = y[i]; k++; }
    m = k;
  }
  *slope = b;
  return 1;
}

static float log1p_approx(float b)   /* |b| < ~0.5 */
{
  return b - b * b / 2 + b * b * b / 3 - b * b * b * b / 4 + b * b * b * b * b / 5;
}

static int pct75_div(float *v, int n, float dt_s, float *out)
{
  if (n == 0) return 0;
  median_f(v, n);                            /* sorts */
  float q = 0.75f * (n - 1);
  int i = (int)q;
  float b = (i + 1 < n) ? v[i] + (q - i) * (v[i + 1] - v[i]) : v[i];
  if (b <= -0.9f || b > 0.5f) return 0;
  *out = log1p_approx(b) / dt_s;
  return 1;
}

static float sliceMax[EF_NSLICE];
static int sliceOk[EF_NSLICE];

void ef_slice_profile(float dt_s, float *prof, int *ok)
{
  for (int i = 0; i < EF_NSLICE; i++) {
    ok[i] = sliceOk[i] && sliceMax[i] > -0.9f && sliceMax[i] <= 0.5f;
    prof[i] = ok[i] ? log1p_approx(sliceMax[i]) / dt_s : 0.0f;
  }
}

int ef_divergence_lr(const ef_hist_t *ref, const ef_hist_t *cur, float dt_s, float *div, int *nslopes,
                     float *divL, int *okL, float *divR, int *okR)
{
  for (int i = 0; i < EF_NSLICE; i++) sliceOk[i] = 0;
  static float pos[NPOS_MAX], sh[NPOS_MAX], conf[NPOS_MAX];
  static float slopes[NSLOPE_MAX], sl[NSLOPE_MAX], sr[NSLOPE_MAX];
  int ns = 0, nl = 0, nr = 0;
  for (int k = 0; k < 2 * EF_NB; k++) {
    int axis = k / EF_NB, b = k % EF_NB;
    int n = axis == 0 ? EF_NX : EF_NY;
    int m = shifts(axis == 0 ? ref->hx[b] : ref->hy[b], axis == 0 ? cur->hx[b] : cur->hy[b], n, pos, sh, conf);
    if (m == 0) continue;
    float pmin = pos[0], pmax = pos[m - 1];
    for (float lo = pmin; lo < pmax - EF_LOCAL / 2.0f && ns < NSLOPE_MAX; lo += EF_LOCAL / 2.0f) {
      float s;
      if (!fit_slope(pos, sh, conf, m, lo, lo + EF_LOCAL, &s)) continue;
      slopes[ns++] = s;
      if (axis == 0) {
        if (lo + EF_LOCAL / 2.0f < 0) { if (nl < NSLOPE_MAX) sl[nl++] = s; }
        else                          { if (nr < NSLOPE_MAX) sr[nr++] = s; }
        float kf = (lo + EF_LOCAL / 2.0f + 60.0f) / 20.0f;           /* slice index, rounded like Python */
        int k = (int)(kf + (kf >= 0 ? 0.5f : -0.5f));
        if (k >= 0 && k < EF_NSLICE && (!sliceOk[k] || s > sliceMax[k])) { sliceMax[k] = s; sliceOk[k] = 1; }
      }
    }
  }
  *nslopes = ns;
  *okL = pct75_div(sl, nl, dt_s, divL);
  *okR = pct75_div(sr, nr, dt_s, divR);
  return pct75_div(slopes, ns, dt_s, div);
}

int ef_divergence(const ef_hist_t *ref, const ef_hist_t *cur, float dt_s, float *div, int *nslopes)
{
  float l, r; int ol, orr;
  return ef_divergence_lr(ref, cur, dt_s, div, nslopes, &l, &ol, &r, &orr);
}

/* ======================================================================================
 * 8-core version. The work is split into independent pieces that each core computes into
 * fixed slots; the final (cheap) fitting reads the slots in the original order, so the
 * results are the same as the single-core functions above.
 * ====================================================================================== */
#ifdef EF_CLUSTER
#include "pmsis.h"
#endif

#define EF_NPX ((EF_NX - 2 * (EF_SEARCH + EF_WIN) + EF_STEP - 1) / EF_STEP)   /* 80 positions per column hist */
#define EF_NPY ((EF_NY - 2 * (EF_SEARCH + EF_WIN) + EF_STEP - 1) / EF_STEP)   /* 46 positions per row hist */
#define EF_NSLOTS (EF_NB * EF_NPX + EF_NB * EF_NPY)

static float slotPos[2 * EF_NB][EF_NPX], slotSh[2 * EF_NB][EF_NPX], slotConf[2 * EF_NB][EF_NPX];
static uint8_t slotOk[2 * EF_NB][EF_NPX];
static int32_t sadCore[EF_NCORES][2 * EF_SEARCH + 1];       /* per-core scratch: no shared statics */
static int32_t medCore[EF_NCORES][2 * EF_SEARCH + 1];

static float median_i_t(const int32_t *v, int n, int32_t *t)
{
  for (int i = 0; i < n; i++) {
    int32_t x = v[i]; int k = i;
    while (k > 0 && t[k - 1] > x) { t[k] = t[k - 1]; k--; }
    t[k] = x;
  }
  return (n & 1) ? (float)t[n / 2] : 0.5f * ((float)t[n / 2 - 1] + (float)t[n / 2]);
}

/* one matching position: exactly the loop body of shifts() */
static void slot_compute(const int32_t *prev, const int32_t *cur, int n, int k, int i, int core)
{
  const int p = EF_SEARCH + EF_WIN + i * EF_STEP;
  slotOk[k][i] = 0;
  if (p >= n - EF_SEARCH - EF_WIN) return;
  const int32_t *ref = prev + p - EF_WIN;
  int32_t mn = ref[0], mx = ref[0];
  for (int q = 1; q <= 2 * EF_WIN; q++) { if (ref[q] < mn) mn = ref[q]; if (ref[q] > mx) mx = ref[q]; }
  if (mx == mn) return;
  int32_t *sad = sadCore[core];
  int best = 0;
  for (int d = -EF_SEARCH; d <= EF_SEARCH; d++) {
    const int32_t *cc = cur + p + d - EF_WIN;
    int32_t s = 0;
    for (int q = 0; q <= 2 * EF_WIN; q++) s += iabs(cc[q] - ref[q]);
    sad[d + EF_SEARCH] = s;
    if (s < sad[best]) best = d + EF_SEARCH;
  }
  float frac = 0.0f;
  if (best > 0 && best < 2 * EF_SEARCH) {
    float den = (float)sad[best - 1] - 2.0f * sad[best] + (float)sad[best + 1];
    if (den > 0) frac = 0.5f * ((float)sad[best - 1] - (float)sad[best + 1]) / den;
  }
  float med = median_i_t(sad, 2 * EF_SEARCH + 1, medCore[core]);
  slotPos[k][i] = p - n / 2.0f;
  slotSh[k][i] = (float)(best - EF_SEARCH) + frac;
  slotConf[k][i] = (med - (float)sad[best]) / (med + 1e-9f);
  slotOk[k][i] = 1;
}

/* histograms: core c does its share of columns (all bands) and of rows */
static void hist_part(const uint8_t *img, ef_hist_t *out, int c, int ncores)
{
  const int cx0 = EF_X0 - EF_SEARCH - EF_WIN;
  const int nrows = EF_Y1 - EF_Y0;
  int j0 = c * EF_NX / ncores, j1 = (c + 1) * EF_NX / ncores;
  for (int b = 0; b < EF_NB; b++) {
    for (int j = j0; j < j1; j++) out->hx[b][j] = 0;
    for (int y = EF_Y0 + band_edge(b, nrows); y < EF_Y0 + band_edge(b + 1, nrows); y++) {
      const uint8_t *row = img + y * EF_W + cx0;
      for (int j = j0; j < j1; j++) out->hx[b][j] += iabs((int32_t)row[j + 2] - (int32_t)row[j]);
    }
  }
  const int ry0 = EF_Y0 - EF_SEARCH - EF_WIN;
  const int ncols = EF_X1 - EF_X0;
  int i0 = c * EF_NY / ncores, i1 = (c + 1) * EF_NY / ncores;
  for (int i = i0; i < i1; i++) {
    const uint8_t *a = img + (ry0 + i) * EF_W;
    const uint8_t *bb = img + (ry0 + i + 2) * EF_W;
    for (int b = 0; b < EF_NB; b++) {
      int32_t s = 0;
      for (int x = EF_X0 + band_edge(b, ncols); x < EF_X0 + band_edge(b + 1, ncols); x++)
        s += iabs((int32_t)bb[x] - (int32_t)a[x]);
      out->hy[b][i] = s;
    }
  }
}

static void slots_part(const ef_hist_t *ref, const ef_hist_t *cur, int c, int ncores)
{
  for (int idx = c; idx < EF_NSLOTS; idx += ncores) {
    int k, i;
    if (idx < EF_NB * EF_NPX) { k = idx / EF_NPX; i = idx % EF_NPX; }
    else { int r = idx - EF_NB * EF_NPX; k = EF_NB + r / EF_NPY; i = r % EF_NPY; }
    if (k < EF_NB) slot_compute(ref->hx[k], cur->hx[k], EF_NX, k, i, c);
    else slot_compute(ref->hy[k - EF_NB], cur->hy[k - EF_NB], EF_NY, k, i, c);
  }
}

typedef struct { const uint8_t *img; ef_hist_t *cur; const ef_hist_t *ref; float dt; } ef_job_t;

/* ---- the fitting part, also on the cluster: compact slots per histogram, line-fit pieces in
   parallel, then combine (same order and same arithmetic as finish(), so identical results) ---- */
#define EF_MAXPIECES NSLOPE_MAX
static float cPos[2 * EF_NB][NPOS_MAX], cSh[2 * EF_NB][NPOS_MAX], cConf[2 * EF_NB][NPOS_MAX];
static int cM[2 * EF_NB];
static int pieceK[EF_MAXPIECES], nPieces;
static float pieceLo[EF_MAXPIECES], pieceVal[EF_MAXPIECES];
static uint8_t pieceOk[EF_MAXPIECES];
static float fsx[EF_NCORES][NPOS_MAX], fsy[EF_NCORES][NPOS_MAX], fsr[EF_NCORES][NPOS_MAX], fsrr[EF_NCORES][NPOS_MAX];
static float res[5];        /* div, divL, divR */
static int resI[4];         /* ok, nslopes, okL, okR */

/* fit_slope() with per-core scratch arrays (identical arithmetic) */
static int fit_slope_s(const float *pos, const float *sh, const float *conf, int n, float lo, float hi, float *slope, int c)
{
  float *x = fsx[c], *y = fsy[c], *r = fsr[c], *rr = fsrr[c];
  int m = 0;
  for (int i = 0; i < n; i++)
    if (conf[i] > 0.3f && pos[i] >= lo && pos[i] < hi) { x[m] = pos[i]; y[m] = sh[i]; m++; }
  if (m < 6) return 0;
  float a = 0, b = 0;
  for (int it = 0; it < 2; it++) {
    float sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < m; i++) { sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]; }
    float den = m * sxx - sx * sx;
    if (den <= 0) return 0;
    b = (m * sxy - sx * sy) / den;
    a = (sy - b * sx) / m;
    for (int i = 0; i < m; i++) { float e = y[i] - (a + b * x[i]); r[i] = e < 0 ? -e : e; }
    for (int i = 0; i < m; i++) rr[i] = r[i];
    float lim = 2.5f * median_f(rr, m);
    if (lim < 1.0f) lim = 1.0f;
    int k = 0;
    for (int i = 0; i < m; i++) if (r[i] < lim) k++;
    if (k == m || k < 6) break;
    k = 0;
    for (int i = 0; i < m; i++) if (r[i] < lim) { x[k] = x[i]; y[k] = y[i]; k++; }
    m = k;
  }
  *slope = b;
  return 1;
}

static void build_pieces(void)          /* one core: same piece order as finish() */
{
  nPieces = 0;
  for (int k = 0; k < 2 * EF_NB; k++) {
    int axis = k / EF_NB, np = axis == 0 ? EF_NPX : EF_NPY, m = 0;
    for (int i = 0; i < np && m < NPOS_MAX; i++)
      if (slotOk[k][i]) { cPos[k][m] = slotPos[k][i]; cSh[k][m] = slotSh[k][i]; cConf[k][m] = slotConf[k][i]; m++; }
    cM[k] = m;
    if (m == 0) continue;
    float pmin = cPos[k][0], pmax = cPos[k][m - 1];
    for (float lo = pmin; lo < pmax - EF_LOCAL / 2.0f && nPieces < EF_MAXPIECES; lo += EF_LOCAL / 2.0f) {
      pieceK[nPieces] = k; pieceLo[nPieces] = lo; nPieces++;
    }
  }
}

static void fit_part(int c, int ncores)
{
  for (int i = c; i < nPieces; i += ncores) {
    int k = pieceK[i];
    pieceOk[i] = fit_slope_s(cPos[k], cSh[k], cConf[k], cM[k], pieceLo[i], pieceLo[i] + EF_LOCAL, &pieceVal[i], c);
  }
}

static void combine(float dt_s)         /* one core */
{
  static float slopes[NSLOPE_MAX], sl[NSLOPE_MAX], sr[NSLOPE_MAX];
  int ns = 0, nl = 0, nr = 0;
  for (int i = 0; i < EF_NSLICE; i++) sliceOk[i] = 0;
  for (int i = 0; i < nPieces && ns < NSLOPE_MAX; i++) {
    if (!pieceOk[i]) continue;
    float s = pieceVal[i], lo = pieceLo[i];
    slopes[ns++] = s;
    if (pieceK[i] < EF_NB) {
      if (lo + EF_LOCAL / 2.0f < 0) { if (nl < NSLOPE_MAX) sl[nl++] = s; }
      else                          { if (nr < NSLOPE_MAX) sr[nr++] = s; }
      float kf = (lo + EF_LOCAL / 2.0f + 60.0f) / 20.0f;
      int q = (int)(kf + (kf >= 0 ? 0.5f : -0.5f));
      if (q >= 0 && q < EF_NSLICE && (!sliceOk[q] || s > sliceMax[q])) { sliceMax[q] = s; sliceOk[q] = 1; }
    }
  }
  resI[1] = ns;
  resI[2] = pct75_div(sl, nl, dt_s, &res[1]);
  resI[3] = pct75_div(sr, nr, dt_s, &res[2]);
  resI[0] = pct75_div(slopes, ns, dt_s, &res[0]);
}

uint32_t efClFreqBefore = 0, efClFreqAfter = 0;
#ifdef EF_CLUSTER
static struct pi_device clusterDev;
static struct pi_cluster_task clTask;
static ef_job_t clJob;

static void cl_worker(void *arg)
{
  ef_job_t *j = (ef_job_t *)arg;
  int c = pi_core_id();
  hist_part(j->img, j->cur, c, EF_NCORES);
  pi_cl_team_barrier();
  if (!j->ref) return;
  slots_part(j->ref, j->cur, c, EF_NCORES);
  pi_cl_team_barrier();
  if (c == 0) build_pieces();
  pi_cl_team_barrier();
  fit_part(c, EF_NCORES);
  pi_cl_team_barrier();
  if (c == 0) combine(j->dt);
}

static void cl_master(void *arg) { pi_cl_team_fork(EF_NCORES, cl_worker, arg); }

int ef_cluster_init(void)
{
  struct pi_cluster_conf conf;
  pi_cluster_conf_init(&conf);
  conf.id = 0;
  pi_open_from_conf(&clusterDev, &conf);
  int r = pi_cluster_open(&clusterDev);
  if (r == 0) {
    efClFreqBefore = pi_freq_get(PI_FREQ_DOMAIN_CL);
    pi_freq_set(PI_FREQ_DOMAIN_CL, 175000000);      /* the default cluster clock is low (SDK examples set 175 MHz) */
    efClFreqAfter = pi_freq_get(PI_FREQ_DOMAIN_CL);
  }
  return r;
}
#else
int ef_cluster_init(void) { return 0; }
#endif

/* the cheap final part (on one core): read the slots in order, local slope pieces, percentiles */
__attribute__((unused)) static int finish(float dt_s, float *div, int *nslopes, float *divL, int *okL, float *divR, int *okR)
{
  static float pos[NPOS_MAX], sh[NPOS_MAX], conf[NPOS_MAX];
  static float slopes[NSLOPE_MAX], sl[NSLOPE_MAX], sr[NSLOPE_MAX];
  int ns = 0, nl = 0, nr = 0;
  for (int i = 0; i < EF_NSLICE; i++) sliceOk[i] = 0;
  for (int k = 0; k < 2 * EF_NB; k++) {
    int axis = k / EF_NB, np = axis == 0 ? EF_NPX : EF_NPY, m = 0;
    for (int i = 0; i < np && m < NPOS_MAX; i++)
      if (slotOk[k][i]) { pos[m] = slotPos[k][i]; sh[m] = slotSh[k][i]; conf[m] = slotConf[k][i]; m++; }
    if (m == 0) continue;
    float pmin = pos[0], pmax = pos[m - 1];
    for (float lo = pmin; lo < pmax - EF_LOCAL / 2.0f && ns < NSLOPE_MAX; lo += EF_LOCAL / 2.0f) {
      float s;
      if (!fit_slope(pos, sh, conf, m, lo, lo + EF_LOCAL, &s)) continue;
      slopes[ns++] = s;
      if (axis == 0) {
        if (lo + EF_LOCAL / 2.0f < 0) { if (nl < NSLOPE_MAX) sl[nl++] = s; }
        else                          { if (nr < NSLOPE_MAX) sr[nr++] = s; }
        float kf = (lo + EF_LOCAL / 2.0f + 60.0f) / 20.0f;
        int q = (int)(kf + (kf >= 0 ? 0.5f : -0.5f));
        if (q >= 0 && q < EF_NSLICE && (!sliceOk[q] || s > sliceMax[q])) { sliceMax[q] = s; sliceOk[q] = 1; }
      }
    }
  }
  *nslopes = ns;
  *okL = pct75_div(sl, nl, dt_s, divL);
  *okR = pct75_div(sr, nr, dt_s, divR);
  return pct75_div(slopes, ns, dt_s, div);
}

int ef_process(const uint8_t *img, ef_hist_t *cur, const ef_hist_t *ref, float dt_s,
               float *div, int *nslopes, float *divL, int *okL, float *divR, int *okR,
               float *prof, int *profOk)
{
  resI[0] = resI[1] = resI[2] = resI[3] = 0;
#ifdef EF_CLUSTER
  clJob.img = img; clJob.cur = cur; clJob.ref = ref; clJob.dt = dt_s;
  pi_cluster_task(&clTask, cl_master, &clJob);
  clTask.stack_size = 2048;           /* master core */
  clTask.slave_stack_size = 1024;     /* each of the 8 cores - all big buffers are static, per core */
  pi_cluster_send_task_to_cl(&clusterDev, &clTask);
#else
  for (int c = 0; c < EF_NCORES; c++) hist_part(img, cur, c, EF_NCORES);
  if (ref) {
    for (int c = 0; c < EF_NCORES; c++) slots_part(ref, cur, c, EF_NCORES);
    build_pieces();
    for (int c = 0; c < EF_NCORES; c++) fit_part(c, EF_NCORES);
    combine(dt_s);
  }
#endif
  for (int i = 0; i < EF_NSLICE; i++) profOk[i] = 0;
  *nslopes = 0; *okL = *okR = 0;
  if (!ref) return 0;
  *nslopes = resI[1];
  *okL = resI[2]; *divL = res[1];
  *okR = resI[3]; *divR = res[2];
  if (resI[0]) *div = res[0];
  ef_slice_profile(dt_s, prof, profOk);
  return resI[0];
}
