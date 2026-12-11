/*
 * lookstop - onboard "see and stop" for the Crazyflie 2.1 Brushless + AI deck.
 *
 * The GAP8 (AI deck app "edgeflow-stop") sends, for every camera frame, the image expansion
 * rate (divergence, 1/s) of the centre of the picture. Here, on the STM32:
 *     distance = forward speed / divergence
 * The speed is the change of the Kalman x position over exactly the time span the two compared
 * images cover (x flow scale). stateEstimate.vx was tried first: on 2026-12-10 it read up to
 * 2.6x higher than the actual position change while hand-carried, making distances ~3x too far.
 * and when the MEDIAN of the last CONFIRM readings is within the stop distance (+ a lead for delay
 * and braking), the drone brakes with a high-level go-to - no laptop in the loop. (Median, not
 * 'all in a row': single noisy readings kept resetting the count on 2026-12-10, stopping 9 cm late.)
 *
 * Parameters (group lookstop): enable, stopcm, lead, confirm, minspd, fscale
 * Log (group ef): div, ok, frame, dist, close, stop, ageus, capus, procus, rx2cmd, rxcnt, gapus
 */
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>

#include "app.h"
#include "FreeRTOS.h"
#include "task.h"
#include "cpx.h"
#include "cpx_internal_router.h"
#include "log.h"
#include "param.h"
#include "usec_time.h"
#include "crtp_commander_high_level.h"

#define DEBUG_MODULE "LOOKSTOP"
#include "debug.h"

typedef struct {
  uint8_t ver;
  uint8_t ok;
  uint16_t nslopes;
  uint32_t frame;
  float div;
  uint32_t dt_us;
  uint32_t proc_us;
  uint32_t age_us;
  uint32_t cap_us;
  float div_l;        /* v2 */
  float div_r;
  uint8_t ok_l;
  uint8_t ok_r;
  int16_t slice[7];   /* v3: expansion x1000 in 7 slices across the picture, 32767 = none */
} __attribute__((packed)) ef_msg_t;
#define EF_MSG_V1_SIZE 28

/* parameters */
static uint8_t enable = 0;
static float stopCm = 60.0f;
static float leadS = 0.7f;           /* tuned on the 2026-12-10 gate flight (median rule) */
static uint8_t confirm = 5;
static float minSpd = 0.08f;
static float fScale = 0.94f;

/* latest message from the GAP8 */
static volatile ef_msg_t rx;
static volatile uint64_t rxTime = 0;
static volatile uint32_t rxCount = 0;

/* recent positions, to get the speed over the image pair's time span */
#define POS_N 160                      /* 160 x 10 ms = 1.6 s */
static uint64_t posT[POS_N];
static float posX[POS_N];
static int posHead = 0, posCount = 0;

static void posAdd(uint64_t t, float x)
{
  posT[posHead] = t; posX[posHead] = x;
  posHead = (posHead + 1) % POS_N;
  if (posCount < POS_N) posCount++;
}

/* x at time t (linear interpolation); returns 0 if t is outside the stored span */
static int posAt(uint64_t t, float *x)
{
  for (int k = 0; k < posCount - 1; k++) {
    int b = (posHead - 1 - k + POS_N) % POS_N;     /* newer */
    int a = (b - 1 + POS_N) % POS_N;               /* older */
    if (posT[a] <= t && t <= posT[b]) {
      float f = (posT[b] > posT[a]) ? (float)(t - posT[a]) / (float)(posT[b] - posT[a]) : 0.0f;
      *x = posX[a] + f * (posX[b] - posX[a]);
      return 1;
    }
  }
  return 0;
}

/* log variables */
static float lDiv = 0, lDist = 999, lVx = 0, lMed = 999, lDistL = 999, lDistR = 999;
static uint8_t lOk = 0, lClose = 0, lStop = 0;
static uint32_t lFrame = 0, lAge = 0, lCap = 0, lProc = 0, lRx2Cmd = 0, lRxCnt = 0, lGap = 0;
static uint16_t lNsl = 0;
static int16_t lS[7] = {32767, 32767, 32767, 32767, 32767, 32767, 32767};

#define MED_MAX 9
static float medBuf[MED_MAX];
static int medN = 0;

static float median(const float *v, int n)
{
  float t[MED_MAX];
  for (int i = 0; i < n; i++) {
    float x = v[i]; int k = i;
    while (k > 0 && t[k - 1] > x) { t[k] = t[k - 1]; k--; }
    t[k] = x;
  }
  return (n & 1) ? t[n / 2] : 0.5f * (t[n / 2 - 1] + t[n / 2]);
}

static void onPacket(const CPXPacket_t *p)
{
  if (p->dataLength < EF_MSG_V1_SIZE) return;
  uint64_t now = usecTimestamp();
  taskENTER_CRITICAL();
  memset((void *)&rx, 0, sizeof(ef_msg_t));                       /* v1 messages: no left/right */
  memcpy((void *)&rx, p->data, p->dataLength < sizeof(ef_msg_t) ? p->dataLength : sizeof(ef_msg_t));
  rxTime = now;
  rxCount++;
  taskEXIT_CRITICAL();
}

void appMain()
{
  DEBUG_PRINT("lookstop app started (waiting for EdgeFlow from the AI deck)\n");
  cpxRegisterAppMessageHandler(onPacket);

  logVarId_t idX = logGetVarId("stateEstimate", "x");
  logVarId_t idY = logGetVarId("stateEstimate", "y");
  logVarId_t idZ = logGetVarId("stateEstimate", "z");
  logVarId_t idVx = logGetVarId("stateEstimate", "vx");
  logVarId_t idYaw = logGetVarId("stateEstimate", "yaw");

  uint32_t seen = 0;
  uint64_t lastRx = 0, lastPos = 0;
  ef_msg_t m;
  while (1) {
    vTaskDelay(M2T(2));
    uint64_t now = usecTimestamp();
    if (now - lastPos >= 10000) { posAdd(now, logGetFloat(idX)); lastPos = now; }
    if (!enable) { lClose = 0; lStop = 0; medN = 0; }   /* armed later: start with an empty buffer */
    if (rxCount == seen) continue;

    taskENTER_CRITICAL();
    memcpy(&m, (const void *)&rx, sizeof m);
    uint64_t tRx = rxTime;
    seen = rxCount;
    taskEXIT_CRITICAL();

    lGap = lastRx ? (uint32_t)(tRx - lastRx) : 0;      /* time between frames as seen here */
    lastRx = tRx;
    lRxCnt = seen; lFrame = m.frame; lOk = m.ok; lDiv = m.div; lNsl = m.nslopes;
    lAge = m.age_us; lCap = m.cap_us; lProc = m.proc_us;

    /* speed over the span of the two images: [capture of older frame, capture of newer frame] */
    float vx = 0.0f;
    if (m.dt_us > 0) {
      uint64_t tNew = tRx - m.age_us - 1000;          /* ~1 ms deck -> STM32 link */
      uint64_t tOld = tNew - m.dt_us;
      float xNew, xOld;
      if (posAt(tNew, &xNew) && posAt(tOld, &xOld)) vx = (xNew - xOld) / (m.dt_us * 1e-6f) * fScale;
    }
    lVx = vx;
    for (int i = 0; i < 7; i++) lS[i] = (m.ver >= 3) ? m.slice[i] : 32767;
    lDistL = (m.ok_l && vx >= minSpd && m.div_l > 1e-3f) ? fminf(999.0f, vx / m.div_l * 100.0f) : 999.0f;
    lDistR = (m.ok_r && vx >= minSpd && m.div_r > 1e-3f) ? fminf(999.0f, vx / m.div_r * 100.0f) : 999.0f;
    int n = confirm < 1 ? 1 : (confirm > MED_MAX ? MED_MAX : confirm);
    if (!m.ok || vx < minSpd || m.div <= 1e-3f) { lClose = 0; lDist = 999; medN = 0; continue; }
    lDist = vx / m.div * 100.0f;
    if (lDist > 999.0f) lDist = 999.0f;
    if (medN < n) medN++; else for (int i = 1; i < n; i++) medBuf[i - 1] = medBuf[i];
    medBuf[medN - 1] = lDist;
    float thr = stopCm + vx * 100.0f * leadS;
    lMed = medN == n ? median(medBuf, n) : 999.0f;
    lClose = (lMed <= thr) ? 1 : 0;

    if (enable && !lStop && lClose) {
      float x = logGetFloat(idX), y = logGetFloat(idY), z = logGetFloat(idZ);
      float yaw = logGetFloat(idYaw) * (float)M_PI / 180.0f;
      float vRaw = logGetFloat(idVx);
      float brake = fminf(0.15f, fmaxf(0.0f, vRaw * 0.5f));
      crtpCommanderHighLevelGoTo(x + brake, y, z, yaw, 1.5f, false);
      lRx2Cmd = (uint32_t)(usecTimestamp() - tRx);
      lStop = 1;
      DEBUG_PRINT("STOP: median camera distance %d cm, speed %d cm/s\n", (int)lMed, (int)(vx * 100));
    }
  }
}

PARAM_GROUP_START(lookstop)
PARAM_ADD(PARAM_UINT8, enable, &enable)
PARAM_ADD(PARAM_FLOAT, stopcm, &stopCm)
PARAM_ADD(PARAM_FLOAT, lead, &leadS)
PARAM_ADD(PARAM_UINT8, confirm, &confirm)
PARAM_ADD(PARAM_FLOAT, minspd, &minSpd)
PARAM_ADD(PARAM_FLOAT, fscale, &fScale)
PARAM_GROUP_STOP(lookstop)

LOG_GROUP_START(ef)
LOG_ADD(LOG_FLOAT, div, &lDiv)
LOG_ADD(LOG_FLOAT, dist, &lDist)
LOG_ADD(LOG_FLOAT, med, &lMed)
LOG_ADD(LOG_FLOAT, distl, &lDistL)
LOG_ADD(LOG_FLOAT, distr, &lDistR)
LOG_ADD(LOG_INT16, s0, &lS[0])
LOG_ADD(LOG_INT16, s1, &lS[1])
LOG_ADD(LOG_INT16, s2, &lS[2])
LOG_ADD(LOG_INT16, s3, &lS[3])
LOG_ADD(LOG_INT16, s4, &lS[4])
LOG_ADD(LOG_INT16, s5, &lS[5])
LOG_ADD(LOG_INT16, s6, &lS[6])
LOG_ADD(LOG_FLOAT, vx, &lVx)
LOG_ADD(LOG_UINT8, ok, &lOk)
LOG_ADD(LOG_UINT8, close, &lClose)
LOG_ADD(LOG_UINT8, stop, &lStop)
LOG_ADD(LOG_UINT16, nsl, &lNsl)
LOG_ADD(LOG_UINT32, frame, &lFrame)
LOG_ADD(LOG_UINT32, ageus, &lAge)
LOG_ADD(LOG_UINT32, capus, &lCap)
LOG_ADD(LOG_UINT32, procus, &lProc)
LOG_ADD(LOG_UINT32, rx2cmd, &lRx2Cmd)
LOG_ADD(LOG_UINT32, rxcnt, &lRxCnt)
LOG_ADD(LOG_UINT32, gapus, &lGap)
LOG_GROUP_STOP(ef)
