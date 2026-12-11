# Crazyflie 2.1 Brushless – autonomous navigation and onboard obstacle avoidance

Research project (Dec 2026): accurate autonomous flight with a **Crazyflie 2.1 Brushless**, **Flow deck v2**
and **AI deck**, moving toward obstacle detection and avoidance that runs **on the drone itself**.

## Results so far

| Stage | What | Result |
|---|---|---|
| Flight accuracy | velocity-gain tuning, drift test, takeoff fix | drift ~3.5 cm per metre flown; takeoff tilt 13° → 5° (Flow deck ignored below 8 cm) |
| Trajectories | uploaded polynomial trajectories (circle 1 m, figure-8 1.2×0.6 m) | 1.4–2.6 cm mean path error |
| AI deck camera | stream froze (aideck-gap8-examples#150) | fixed with a JPEG build at 10 fps (frame *size* caused the freeze) |
| Path planning | A* around known boxes, smoothed, flown as a trajectory | `plan_path.py` |
| Camera calibration | checkerboard shown on a screen, guided by voice | f = 186 px, 0.33 px error; ArUco distance check ±1 cm after a constant offset |
| See and stop (laptop vision) | image-expansion (looming) distance = speed / divergence | camera stop at 64 cm (posters), 76 cm (gate), target 60 |
| **Onboard stop** | EdgeFlow on the GAP8 → STM32 app brakes by itself | **51 / 55 cm** (target 60); capture-end → brake command ~26–36 ms |
| **8-core GAP8 cluster** | EdgeFlow parallelised on the cluster at 175 MHz | **63 → 15 ms per frame, 7.1 → 10.6 fps**, results bit-identical |
| Go-around (onboard detection) | drone stops itself, picks the side and sidestep from a 7-slice camera profile, plans around it | 2026-12-11: 4/4 flights correct side, sidestep 54–62 cm, goal reached |
| Neural network (v0) | 72k-weight CNN, single image → distance (`nn/`) | leave-one-recording-out: 54% within ±20% (posters good, unseen gate fails) – needs OptiTrack-labelled data |

Full write-up of what runs where: [`onboard_vs_laptop.md`](onboard_vs_laptop.md).

## Layout

```
*.py                     laptop scripts (cflib): tests, planning, flights, plots
*_results.json, *_log_*.csv, goaround_*.json, onboard_stop_*.json, look_*.json   flight data
aideck/                  camera tools (calibration, ArUco, viewers), EdgeFlow reference (Python),
  gap8/                  GAP8 programs: edgeflow-stop (onboard detection, 8 cores), patched JPEG streamer
  aideck_gap8_*.bin      built GAP8 images (current: aideck_gap8_edgeflow_stop.bin)
  camera_calib.json      AI deck camera calibration
  print/                 checkerboard + ArUco PDFs
firmware/
  app_lookstop/          STM32 app (Crazyflie out-of-tree app): receives EdgeFlow, computes distance, brakes
  cf21bl_lookstop.bin    built STM32 firmware with the app; cf21bl_stock_2026.08.bin = stock build
videos/                  AI deck camera recordings (incl. the first two successful camera stops)
email_graphs/            figures for progress reports
explainer/               explainer video
```

## Main scripts

| Script | Purpose |
|---|---|
| `cf_common.py` | connect, preflight, flow-off takeoff |
| `accuracy_test.py`, `drift_test.py`, `takeoff_test.py`, `link_test.py` | flight accuracy tests |
| `trajectory_test.py`, `plan_path.py` | smooth trajectories, A* path planning |
| `look_and_stop.py`, `go_around.py` | laptop-vision stop / go-around (AI deck streams video) |
| `onboard_stop.py` | **onboard** stop: bench test and flight, logs timing |
| `go_around_onboard.py` | **onboard** detection + go-around; `--quick --fly` needs no measuring, chooses side and sidestep |
| `aideck/calibrate_camera.py --screen` | camera calibration with the board on screen + voice guidance |
| `aideck/aruco_distance.py --screen` | marker distance check, records automatically |
| `aideck/edgeflow.py` | Python reference of the onboard algorithm (C version must match it) |
| `nn/build_dataset.py`, `nn/train.py` | build labelled dataset from recordings, train + test the distance network, export ONNX |

Example: `python go_around_onboard.py --quick --fly`

## Setup (not in the repo – rebuild locally)

- Python: `crazyflie-env` (cflib 0.1.34, numpy) for flying; `aideck-env` (opencv-python 5.1, matplotlib) for vision.
- Crazyflie firmware **2026.08** (the version in crazyflie-release 2026.10), cloned to `src/crazyflie-firmware`;
  ARM GNU toolchain 15.3 in `tools/arm-gnu-toolchain`. Build the app: `cd firmware/app_lookstop && make`
  (the Makefile builds the config without the firmware's GNU-only merge script, which fails on macOS).
- GAP8: LARICS fork of aideck-gap8-examples + `bitcraze/aideck` Docker image (see `aideck/gap8/README.md`).
- Flash: `python -m cfloader flash firmware/cf21bl_lookstop.bin stm32-fw -w radio://0/80/2M/E7E7E7E7E7`
  and `... aideck/aideck_gap8_edgeflow_stop.bin deck-bcAI:gap8-fw ...`.

## Next

OptiTrack ground truth (from 2026-12-14), tracking filter + "stop then verify", slide-and-look sidestep,
neural network on the GAP8 cluster.
