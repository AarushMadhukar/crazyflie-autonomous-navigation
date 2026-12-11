"""Show the calibration checkerboard full-screen (no printer needed).

  ~/crazyflie/aideck-env/bin/python ~/crazyflie/aideck/show_checkerboard.py

9 x 6 squares (8 x 5 inner corners - what calibrate_camera.py looks for), as large as the screen
allows, with a white border. Measure ONE square on the screen with a ruler (mm) and pass it to
calibrate_camera.py as --square. Press Q or Esc to close.
Turn screen brightness up and avoid reflections of lamps/windows on the screen.
"""
import cv2
import numpy as np

COLS, ROWS = 9, 6
WIN = 'Checkerboard (Q / Esc = close)'


def main():
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(WIN, np.full((200, 200), 255, np.uint8))
    cv2.waitKey(300)
    _, _, w, h = cv2.getWindowImageRect(WIN)
    w, h = max(w, 800), max(h, 500)
    sq = int(min(w / (COLS + 1), h / (ROWS + 1)))          # half a square of white border all round
    img = np.full((h, w), 255, np.uint8)
    x0, y0 = (w - COLS * sq) // 2, (h - ROWS * sq) // 2
    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 0:
                img[y0 + r * sq:y0 + (r + 1) * sq, x0 + c * sq:x0 + (c + 1) * sq] = 0
    print(f'Showing {COLS} x {ROWS} squares, {sq} screen pixels each.')
    print('Measure ONE black square side-to-side with a ruler, in mm. Q or Esc closes.')
    while True:
        cv2.imshow(WIN, img)
        k = cv2.waitKey(100) & 0xFF
        if k in (ord('q'), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
