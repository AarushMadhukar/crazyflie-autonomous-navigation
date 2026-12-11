# What runs where (current setup, 2026-12-10)

## On the Crazyflie (STM32F405 main processor, firmware 2026.10)
- State estimation: extended Kalman filter fusing IMU + Flow deck v2 (optical flow + ToF height)
- All control loops: rate, attitude, velocity and position PID (500 Hz / 100 Hz)
- High-level commander: takeoff, landing, go_to, and following uploaded polynomial trajectories
  (circle, figure-8, the planned path around an obstacle are all executed onboard once uploaded)
- Supervisor / arming, battery monitoring

## On the AI deck (GAP8 + ESP32)
- GAP8: capture 324x244 greyscale image, JPEG-compress, hand to the ESP32 (~7 frames/s)
- ESP32: send the images over Wi-Fi (TCP) to the laptop
- No vision processing runs on the AI deck yet

## On the laptop (Python, sends commands over the Crazyradio)
- Vision: feature tracking (OpenCV Lucas-Kanade) and image-expansion (divergence) estimate
- Distance = Flow-deck speed / divergence; the stop decision (5 consecutive close readings)
- Locating the obstacle and A* path planning around it
- Fitting the path to polynomial pieces and uploading them to the drone
- Logging (position estimate, camera readings, video)

## Path of one control decision
camera capture (GAP8) -> JPEG -> Wi-Fi (ESP32) -> laptop decode + tracking + decision
-> Crazyradio command -> high-level commander on the STM32 -> controllers -> motors

Estimated end-to-end delay from image capture to the drone acting on it: ~0.25 s
(from aligning camera readings with the drone's motion; a direct measurement is planned).

## Plan to move it onboard
1. Replace the laptop's feature tracking with a lightweight divergence method suited to a
   microcontroller (edge-histogram "EdgeFlow", TU Delft) - validated on recorded flights first.
2. Run it on the GAP8; send the divergence to the STM32 over the deck's UART link (CPX).
3. A Crazyflie app on the STM32 combines it with the Kalman velocity and stops the drone itself.
   The laptop is then only needed to start the flight and to log.
4. Later: the obstacle placement and a small grid planner on the STM32 for the go-around.
