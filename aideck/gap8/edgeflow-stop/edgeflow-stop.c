/**
 * ,---------,       ____  _ __
 * |  ,-^-,  |      / __ )(_) /_______________ _____  ___
 * | (  O  ) |     / __  / / __/ ___/ ___/ __ `/_  / / _ \
 * | / ,--´  |    / /_/ / / /_/ /__/ /  / /_/ / / /_/  __/
 *    +------`   /_____/_/\__/\___/_/   \__,_/ /___/\___/
 *
 * AI-deck GAP8
 *
 * Copyright (C) 2022 Bitcraze AB
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, in version 3.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 *
 * EdgeFlow obstacle detection on the GAP8 (based on the LARICS/Bitcraze WiFi image streamer).
 *
 * Every camera frame: compute edge histograms, estimate the image expansion (divergence)
 * against the frame ~0.3 s earlier, and send it to the Crazyflie's STM32 over CPX
 * (function APP). The STM32 app "lookstop" turns it into a distance and stops the drone.
 * When a Wi-Fi client is connected, every STREAM_EVERY-th frame is also sent as JPEG video
 * (for checking/recording only - the detection does not depend on Wi-Fi).
 */
#include "pmsis.h"

#include "bsp/bsp.h"
#include "bsp/camera/himax.h"
#include "bsp/buffer.h"
#include "gaplib/jpeg_encoder.h"
#include "stdio.h"

#include "cpx.h"
#include "wifi.h"
#include "edgeflow.h"

#define IMG_ORIENTATION 0x0101
#define CAM_WIDTH 324
#define CAM_HEIGHT 244

static pi_task_t task1;
static unsigned char *imgBuff;
static struct pi_device camera;
static pi_buffer_t buffer;

static EventGroupHandle_t evGroup;
#define CAPTURE_DONE_BIT (1 << 0)

// Performance menasuring variables
static uint32_t start = 0;
static uint32_t captureTime = 0;
static uint32_t transferTime = 0;
static uint32_t encodingTime = 0;
// #define OUTPUT_PROFILING_DATA

static int open_pi_camera_himax(struct pi_device *device)
{
  struct pi_himax_conf cam_conf;

  pi_himax_conf_init(&cam_conf);

  cam_conf.format = PI_CAMERA_QVGA;

  pi_open_from_conf(device, &cam_conf);
  if (pi_camera_open(device))
    return -1;

  // rotate image
  pi_camera_control(device, PI_CAMERA_CMD_START, 0);
  uint8_t set_value = 3;
  uint8_t reg_value;
  pi_camera_reg_set(device, IMG_ORIENTATION, &set_value);
  pi_time_wait_us(1000000);
  pi_camera_reg_get(device, IMG_ORIENTATION, &reg_value);
  if (set_value != reg_value)
  {
    cpxPrintToConsole(LOG_TO_CRTP, "Failed to rotate camera image\n");
    return -1;
  }
  pi_camera_control(device, PI_CAMERA_CMD_STOP, 0);
  pi_camera_control(device, PI_CAMERA_CMD_AEG_INIT, 0);

  return 0;
}

static int wifiConnected = 0;
static int wifiClientConnected = 0;

static CPXPacket_t rxp;
void rx_task(void *parameters)
{
  while (1)
  {
    cpxReceivePacketBlocking(CPX_F_WIFI_CTRL, &rxp);

    WiFiCTRLPacket_t * wifiCtrl = (WiFiCTRLPacket_t*) rxp.data;

    switch (wifiCtrl->cmd)
    {
      case WIFI_CTRL_STATUS_WIFI_CONNECTED:
        cpxPrintToConsole(LOG_TO_CRTP, "Wifi connected (%u.%u.%u.%u)\n",
                          wifiCtrl->data[0], wifiCtrl->data[1],
                          wifiCtrl->data[2], wifiCtrl->data[3]);
        wifiConnected = 1;
        break;
      case WIFI_CTRL_STATUS_CLIENT_CONNECTED:
        cpxPrintToConsole(LOG_TO_CRTP, "Wifi client connection status: %u\n", wifiCtrl->data[0]);
        wifiClientConnected = wifiCtrl->data[0];
        break;
      default:
        break;
    }
  }
}

static void capture_done_cb(void *arg)
{
  xEventGroupSetBits(evGroup, CAPTURE_DONE_BIT);
}

typedef struct
{
  uint8_t magic;
  uint16_t width;
  uint16_t height;
  uint8_t depth;
  uint8_t type;
  uint32_t size;
} __attribute__((packed)) img_header_t;

static jpeg_encoder_t jpeg_encoder;

typedef enum
{
  RAW_ENCODING = 0,
  JPEG_ENCODING = 1
} __attribute__((packed)) StreamerMode_t;

pi_buffer_t header;
uint32_t headerSize;
pi_buffer_t footer;
uint32_t footerSize;
pi_buffer_t jpeg_data;
uint32_t jpegSize;

#ifndef STREAM_JPEG
#define STREAM_JPEG 1
#endif
#ifndef FRAME_MS
#define FRAME_MS 333
#endif
static StreamerMode_t streamerMode = STREAM_JPEG ? JPEG_ENCODING : RAW_ENCODING;

static CPXPacket_t txp;

void createImageHeaderPacket(CPXPacket_t * packet, uint32_t imgSize, StreamerMode_t imgType) {
  img_header_t *imgHeader = (img_header_t *) packet->data;
  imgHeader->magic = 0xBC;
  imgHeader->width = CAM_WIDTH;
  imgHeader->height = CAM_HEIGHT;
  imgHeader->depth = 1;
  imgHeader->type = imgType;
  imgHeader->size = imgSize;
  packet->dataLength = sizeof(img_header_t);
}

void sendBufferViaCPX(CPXPacket_t * packet, uint8_t * buffer, uint32_t bufferSize) {
  uint32_t offset = 0;
  uint32_t size = 0;
  do {
    size = sizeof(packet->data);
    if (offset + size > bufferSize)
    {
      size = bufferSize - offset;
    }
    memcpy(packet->data, &buffer[offset], sizeof(packet->data));
    packet->dataLength = size;
    cpxSendPacketBlocking(packet);
    offset += size;
  } while (size == sizeof(packet->data));
}

#ifdef SETUP_WIFI_AP
void setupWiFi(void) {
  static char ssid[] = "WiFi streaming example";
  cpxPrintToConsole(LOG_TO_CRTP, "Setting up WiFi AP\n");
  // Set up the routing for the WiFi CTRL packets
  txp.route.destination = CPX_T_ESP32;
  rxp.route.source = CPX_T_GAP8;
  txp.route.function = CPX_F_WIFI_CTRL;
  txp.route.version = CPX_VERSION;
  WiFiCTRLPacket_t * wifiCtrl = (WiFiCTRLPacket_t*) txp.data;

  wifiCtrl->cmd = WIFI_CTRL_SET_SSID;
  memcpy(wifiCtrl->data, ssid, sizeof(ssid));
  txp.dataLength = sizeof(ssid);
  cpxSendPacketBlocking(&txp);

  wifiCtrl->cmd = WIFI_CTRL_WIFI_CONNECT;
  wifiCtrl->data[0] = 0x01;
  txp.dataLength = 2;
  cpxSendPacketBlocking(&txp);
}
#endif


#ifndef STREAM_EVERY
#define STREAM_EVERY 2          /* send every 2nd frame as video when a client is connected */
#endif
#define WINDOW_US 300000        /* compare with the frame ~0.3 s earlier (same as the laptop) */
#define RING 10                  /* frames kept (~1 s); banded histograms are 4.4 KB each */

typedef struct {
  uint8_t ver;        /* 1 */
  uint8_t ok;         /* 1 = div valid */
  uint16_t nslopes;   /* local slopes used */
  uint32_t frame;     /* frame counter */
  float div;          /* expansion rate, 1/s */
  uint32_t dt_us;     /* time between the two frames compared */
  uint32_t proc_us;   /* EdgeFlow computing time */
  uint32_t age_us;    /* capture finished -> this message sent */
  uint32_t cap_us;    /* capture duration (exposure + readout) */
  float div_l;        /* v2: expansion rate of the LEFT half of the picture */
  float div_r;        /* v2: ... and of the RIGHT half */
  uint8_t ok_l;       /* v2: 1 = div_l valid */
  uint8_t ok_r;       /* v2: 1 = div_r valid */
  int16_t slice[7];   /* v3: expansion rate x1000 in 7 slices across the picture (left to right), 32767 = none */
} __attribute__((packed)) ef_msg_t;

static ef_hist_t ring[RING];
static uint32_t ringT[RING];
static int ringN = 0, ringHead = 0;
static CPXPacket_t efp;

void camera_task(void *parameters)
{
  vTaskDelay(2000);

#ifdef SETUP_WIFI_AP
  setupWiFi();
#endif

  cpxPrintToConsole(LOG_TO_CRTP, "Starting EdgeFlow camera task...\n");
  uint32_t resolution = CAM_WIDTH * CAM_HEIGHT;
  imgBuff = (unsigned char *)pmsis_l2_malloc(resolution);
  cpxPrintToConsole(LOG_TO_CRTP, "EF: allocating image\n");
  if (imgBuff == NULL) { cpxPrintToConsole(LOG_TO_CRTP, "Failed to allocate Memory for Image \n"); return; }
  if (open_pi_camera_himax(&camera)) { cpxPrintToConsole(LOG_TO_CRTP, "Failed to open camera\n"); return; }

  struct jpeg_encoder_conf enc_conf;
  jpeg_encoder_conf_init(&enc_conf);
  enc_conf.width = CAM_WIDTH;
  enc_conf.height = CAM_HEIGHT;
  enc_conf.flags = 0;
  if (jpeg_encoder_open(&jpeg_encoder, &enc_conf)) { cpxPrintToConsole(LOG_TO_CRTP, "Failed initialize JPEG encoder\n"); return; }

  pi_buffer_init(&buffer, PI_BUFFER_TYPE_L2, imgBuff);
  pi_buffer_set_format(&buffer, CAM_WIDTH, CAM_HEIGHT, 1, PI_BUFFER_FORMAT_GRAY);
  header.size = 1024; header.data = pmsis_l2_malloc(1024);
  footer.size = 10;   footer.data = pmsis_l2_malloc(10);
  jpeg_data.size = 1024 * 15; jpeg_data.data = pmsis_l2_malloc(1024 * 15);
  if (header.data == 0 || footer.data == 0 || jpeg_data.data == 0) {
    cpxPrintToConsole(LOG_TO_CRTP, "Could not allocate memory for JPEG image\n");
    return;
  }
  jpeg_encoder_header(&jpeg_encoder, &header, &headerSize);
  jpeg_encoder_footer(&jpeg_encoder, &footer, &footerSize);
  pi_camera_control(&camera, PI_CAMERA_CMD_STOP, 0);

  cpxInitRoute(CPX_T_GAP8, CPX_T_WIFI_HOST, CPX_F_APP, &txp.route);
  cpxInitRoute(CPX_T_GAP8, CPX_T_STM32, CPX_F_APP, &efp.route);
  int useCluster = (ef_cluster_init() == 0);
  extern uint32_t efClFreqBefore, efClFreqAfter;
  cpxPrintToConsole(LOG_TO_CRTP, "EF: camera + JPEG ready, cluster %s (clock %u -> %u MHz), starting loop\n",
                    useCluster ? "ON (8 cores)" : "FAILED - single core",
                    (unsigned)(efClFreqBefore / 1000000), (unsigned)(efClFreqAfter / 1000000));
  static ef_hist_t chk;                       /* on-drone check: single-core result for comparison */

  uint32_t frame = 0;
  uint32_t lastPrint = 0;
  uint32_t timeouts = 0;
  while (1)
  {
    uint32_t t0 = pi_time_get_us();
    pi_camera_capture_async(&camera, imgBuff, resolution, pi_task_callback(&task1, capture_done_cb, NULL));
    pi_camera_control(&camera, PI_CAMERA_CMD_START, 0);
    EventBits_t got = xEventGroupWaitBits(evGroup, CAPTURE_DONE_BIT, pdTRUE, pdFALSE, (TickType_t)(500 / portTICK_PERIOD_MS));
    pi_camera_control(&camera, PI_CAMERA_CMD_STOP, 0);
    if (!(got & CAPTURE_DONE_BIT)) {                 /* camera did not deliver: retry instead of hanging */
      timeouts++;
      if (timeouts <= 5 || timeouts % 50 == 0)
        cpxPrintToConsole(LOG_TO_CRTP, "EF: capture timeout #%u (frame %u)\n", (unsigned)timeouts, (unsigned)frame);
      vTaskDelay(20 / portTICK_PERIOD_MS);
      continue;
    }
    uint32_t tCap = pi_time_get_us();
    if (frame <= 3) cpxPrintToConsole(LOG_TO_CRTP, "EF: frame %u captured\n", (unsigned)frame);

    /* --- EdgeFlow on the 8-core cluster --- */
    int cur = ringHead;
    int refIdx = -1;
    uint32_t age = 0;
    for (int k = 1; k <= ringN && k < RING; k++) {     /* newest earlier frame at least WINDOW_US old */
      int idx = (cur - k + RING) % RING;
      uint32_t a = tCap - ringT[idx];
      if (a >= WINDOW_US) { refIdx = idx; age = a; break; }
    }
    ef_msg_t *m = (ef_msg_t *)efp.data;
    m->ver = 3; m->ok = 0; m->nslopes = 0; m->div = 0.0f; m->dt_us = 0;
    m->div_l = m->div_r = 0.0f; m->ok_l = m->ok_r = 0;
    for (int i = 0; i < 7; i++) m->slice[i] = 32767;
    float d = 0, dl = 0, dr = 0, prof[EF_NSLICE];
    int ns = 0, okl = 0, okr = 0, pok[EF_NSLICE], ok = 0;
    uint32_t tp0 = pi_time_get_us();
    if (useCluster) {
      ok = ef_process(imgBuff, &ring[cur], refIdx >= 0 ? &ring[refIdx] : 0, age * 1e-6f,
                      &d, &ns, &dl, &okl, &dr, &okr, prof, pok);
    } else {
      ef_hist(imgBuff, &ring[cur]);
      for (int i = 0; i < EF_NSLICE; i++) pok[i] = 0;
      if (refIdx >= 0) {
        ok = ef_divergence_lr(&ring[refIdx], &ring[cur], age * 1e-6f, &d, &ns, &dl, &okl, &dr, &okr);
        ef_slice_profile(age * 1e-6f, prof, pok);
      }
    }
    uint32_t tp1 = pi_time_get_us();
    ringT[cur] = tCap;
    ringHead = (ringHead + 1) % RING;
    if (ringN < RING) ringN++;
    if (refIdx >= 0) {
      if (ok) { m->ok = 1; m->div = d; }
      m->div_l = dl; m->ok_l = okl; m->div_r = dr; m->ok_r = okr;
      for (int i = 0; i < EF_NSLICE; i++) {
        float v = prof[i] * 1000.0f;
        m->slice[i] = !pok[i] ? 32767 : (int16_t)(v > 32000.0f ? 32000 : (v < -32000.0f ? -32000 : v));
      }
      m->nslopes = ns;
      m->dt_us = age;
    }
    m->frame = frame++;
    m->cap_us = tCap - t0;
    m->proc_us = tp1 - tp0;
    m->age_us = pi_time_get_us() - tCap;
    efp.dataLength = sizeof(ef_msg_t);
    cpxSendPacketBlocking(&efp);
    if (frame <= 4) cpxPrintToConsole(LOG_TO_CRTP, "EF: frame %u sent to STM32\n", (unsigned)(frame - 1));

    /* on-drone check every 50 frames: the old single-core code on the same images must agree */
    if (useCluster && refIdx >= 0 && (frame % 50) == 0) {
      ef_hist(imgBuff, &chk);
      int sameHist = memcmp(&chk, &ring[cur], sizeof chk) == 0;
      float d1 = 0, l1, r1; int ns1, ol1, or1;
      int ok1 = ef_divergence_lr(&ring[refIdx], &chk, age * 1e-6f, &d1, &ns1, &l1, &ol1, &r1, &or1);
      cpxPrintToConsole(LOG_TO_CRTP, "EF check frame %u: histograms %s, div 8-core %d single %d (x1e6), %s\n",
                        (unsigned)(frame - 1), sameHist ? "SAME" : "DIFFERENT", (int)(d * 1e6f), (int)(d1 * 1e6f),
                        (ok == ok1 && ns == ns1) ? "agree" : "DISAGREE");
    }
    if (frame <= 3 || frame == 10 || tCap - lastPrint > 5000000) {                 /* status line every 5 s in the console */
      cpxPrintToConsole(LOG_TO_CRTP, "EF frame %u: cap %u us, proc %u us, div %d/1000 (%s)\n",
                        (unsigned)m->frame, (unsigned)m->cap_us, (unsigned)m->proc_us,
                        (int)(m->div * 1000), m->ok ? "ok" : "none");
      lastPrint = tCap;
    }

    /* --- optional video for checking --- */
    if (wifiClientConnected == 1 && (frame % STREAM_EVERY) == 0)
    {
      jpeg_encoder_process(&jpeg_encoder, &buffer, &jpeg_data, &jpegSize);
      uint32_t imgSize = headerSize + jpegSize + footerSize;
      createImageHeaderPacket(&txp, imgSize, JPEG_ENCODING);
      cpxSendPacketBlocking(&txp);
      memcpy(txp.data, header.data, headerSize);
      txp.dataLength = headerSize;
      cpxSendPacketBlocking(&txp);
      sendBufferViaCPX(&txp, (uint8_t*) jpeg_data.data, jpegSize);
      memcpy(txp.data, footer.data, footerSize);
      txp.dataLength = footerSize;
      cpxSendPacketBlocking(&txp);
    }

    uint32_t spent_ms = (pi_time_get_us() - t0) / 1000;
    if (spent_ms < FRAME_MS) vTaskDelay((FRAME_MS - spent_ms) / portTICK_PERIOD_MS);
    else vTaskDelay(10 / portTICK_PERIOD_MS);       /* always give the camera a short break between frames */
  }
}

#define LED_PIN 2
static pi_device_t led_gpio_dev;
void hb_task(void *parameters)
{
  (void)parameters;
  char *taskname = pcTaskGetName(NULL);

  // Initialize the LED pin
  pi_gpio_pin_configure(&led_gpio_dev, LED_PIN, PI_GPIO_OUTPUT);

  const TickType_t xDelay = 500 / portTICK_PERIOD_MS;

  while (1)
  {
    pi_gpio_pin_write(&led_gpio_dev, LED_PIN, 1);
    vTaskDelay(xDelay);
    pi_gpio_pin_write(&led_gpio_dev, LED_PIN, 0);
    vTaskDelay(xDelay);
  }
}

void start_example(void)
{
  struct pi_uart_conf conf;
  struct pi_device device;
  pi_uart_conf_init(&conf);
  conf.baudrate_bps = 115200;

  pi_open_from_conf(&device, &conf);
  if (pi_uart_open(&device))
  {
    printf("[UART] open failed !\n");
    pmsis_exit(-1);
  }

  cpxInit();
  cpxEnableFunction(CPX_F_WIFI_CTRL);

  cpxPrintToConsole(LOG_TO_CRTP, "-- EdgeFlow obstacle detection --\n");

  evGroup = xEventGroupCreate();

  BaseType_t xTask;

  xTask = xTaskCreate(hb_task, "hb_task", configMINIMAL_STACK_SIZE * 2,
                      NULL, tskIDLE_PRIORITY + 1, NULL);
  if (xTask != pdPASS)
  {
    cpxPrintToConsole(LOG_TO_CRTP, "HB task did not start !\n");
    pmsis_exit(-1);
  }

  xTask = xTaskCreate(camera_task, "camera_task", configMINIMAL_STACK_SIZE * 16,
                      NULL, tskIDLE_PRIORITY + 1, NULL);

  if (xTask != pdPASS)
  {
    cpxPrintToConsole(LOG_TO_CRTP, "Camera task did not start !\n");
    pmsis_exit(-1);
  }

  xTask = xTaskCreate(rx_task, "rx_task", configMINIMAL_STACK_SIZE * 2,
                      NULL, tskIDLE_PRIORITY + 1, NULL);

  if (xTask != pdPASS)
  {
    cpxPrintToConsole(LOG_TO_CRTP, "RX task did not start !\n");
    pmsis_exit(-1);
  }

  while (1)
  {
    pi_yield();
  }
}

int main(void)
{
  pi_bsp_init();

  // Increase the FC freq to 250 MHz
  pi_freq_set(PI_FREQ_DOMAIN_FC, 250000000);
  __pi_pmu_voltage_set(PI_PMU_DOMAIN_FC, 1200);

  return pmsis_kickoff((void *)start_example);
}
