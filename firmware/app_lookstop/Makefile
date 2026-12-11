# Crazyflie app "lookstop": receives EdgeFlow image-expansion from the AI deck GAP8 and stops the drone.
# Build (macOS-safe - the firmware's config-merge script needs GNU tools, so the config is made in one step):
#   PATH=~/crazyflie/tools/arm-gnu-toolchain/bin:$PATH make
CRAZYFLIE_BASE := $(abspath ../../src/crazyflie-firmware)
ARGS := -C $(CRAZYFLIE_BASE) OOT=$(CURDIR) KBUILD_OUTPUT=$(CURDIR)/build

all:
	mkdir -p build
	cat $(CRAZYFLIE_BASE)/configs/cf21bl_defconfig app-config > build/allconfig
	$(MAKE) $(ARGS) KCONFIG_ALLCONFIG=$(CURDIR)/build/allconfig alldefconfig
	@grep -q '^CONFIG_APP_ENABLE=y' build/.config || (echo 'ERROR: app layer not enabled in .config'; exit 1)
	$(MAKE) $(ARGS)

clean:
	rm -rf build
