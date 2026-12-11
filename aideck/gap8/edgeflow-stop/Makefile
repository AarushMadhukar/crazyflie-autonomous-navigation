io=uart
PMSIS_OS = freertos

ifeq ($(SETUP_WIFI_AP), 1)
APP_CFLAGS += -DSETUP_WIFI_AP
endif

STREAM_JPEG ?= 1
FRAME_MS ?= 66
STREAM_EVERY ?= 2
APP_CFLAGS += -DSTREAM_JPEG=$(STREAM_JPEG) -DFRAME_MS=$(FRAME_MS) -DSTREAM_EVERY=$(STREAM_EVERY)

APP = edgeflow-stop
APP_SRCS += edgeflow-stop.c edgeflow.c ../../../lib/cpx/src/com.c ../../../lib/cpx/src/cpx.c
APP_CFLAGS += -O3 -g
APP_CFLAGS += -DEF_CLUSTER
APP_INC=../../../lib/cpx/inc
APP_CFLAGS += -DconfigUSE_TIMERS=1 -DINCLUDE_xTimerPendFunctionCall=1

CONFIG_GAP_LIB_JPEG = 1

RUNNER_CONFIG = $(CURDIR)/config.ini


include $(RULES_DIR)/pmsis_rules.mk
