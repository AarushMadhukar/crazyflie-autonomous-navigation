# GAP8 (AI deck) programs

These are the programs written/modified for the AI deck's GAP8 chip. They build inside the
[LARICS fork of aideck-gap8-examples](https://github.com/larics/aideck-gap8-examples) (it provides
`lib/cpx`, the build scripts and the JPEG streamer base). To build, copy a folder into
`<larics-gap8>/examples/other/` and run, from the fork's root, inside the `bitcraze/aideck` Docker image:

```bash
docker run --rm --platform linux/amd64 -v "$PWD":/module bitcraze/aideck \
  bash -c "./tools/build/make-example examples/other/edgeflow-stop clean build image SETUP_WIFI_AP=1"
```

Flash over the radio:
```bash
python -m cfloader flash BUILD/GAP8_V2/GCC_RISCV_FREERTOS/target.board.devices.flash.img deck-bcAI:gap8-fw -w radio://0/80/2M/E7E7E7E7E7
```

- `edgeflow-stop/` - onboard obstacle detection: EdgeFlow (edge-histogram image expansion) on the
  8-core cluster at 175 MHz (~15 ms/frame, ~10.6 fps), 3 bands, left/right halves and a 7-slice
  profile, sent to the STM32 over CPX (message v3). Streams JPEG video only when a Wi-Fi client is connected.
- `wifi-img-streamer-patched/` - the LARICS JPEG streamer with `STREAM_JPEG` / `FRAME_MS` build flags
  (the 10 fps JPEG build fixed the stream-freeze issue, aideck-gap8-examples#150).
