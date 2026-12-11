"""Make the printable sheets for camera calibration and marker tests (A4 PDFs).

  ~/crazyflie/aideck-env/bin/python ~/crazyflie/aideck/make_print_files.py

Creates in ~/crazyflie/aideck/print/:
  checkerboard.pdf  9 x 6 squares of 20 mm (8 x 5 inner corners) for calibration
  markers.pdf       ArUco markers ID 0-3 (dictionary 4x4_50), 120 mm black square, one per page
Print at 100% / "Actual size" (NOT "fit to page"), then measure with a ruler.
"""
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'print')
A4 = (210, 297)                  # mm
MM = 1 / 25.4                    # inch per mm
SQUARE_MM, COLS, ROWS = 20, 9, 6
MARKER_MM, MARKER_IDS = 120, (0, 1, 2, 3)
DICT = cv2.aruco.DICT_4X4_50


def page():
    fig = plt.figure(figsize=(A4[0] * MM, A4[1] * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, A4[0]); ax.set_ylim(0, A4[1]); ax.axis('off')
    return fig, ax


def place(ax, img, x_mm, y_mm, w_mm, h_mm):
    ax.imshow(img, cmap='gray', vmin=0, vmax=255, interpolation='nearest',
              extent=(x_mm, x_mm + w_mm, y_mm, y_mm + h_mm))


def main():
    os.makedirs(OUT, exist_ok=True)
    # checkerboard
    board = np.kron((np.indices((ROWS, COLS)).sum(0) % 2 == 0).astype(np.uint8) * 255,
                    np.ones((1, 1), np.uint8))
    board = 255 - board                                  # dark top-left square
    w, h = COLS * SQUARE_MM, ROWS * SQUARE_MM
    with PdfPages(os.path.join(OUT, 'checkerboard.pdf')) as pdf:
        fig, ax = page()
        place(ax, board, (A4[0] - w) / 2, (A4[1] - h) / 2, w, h)
        ax.text(A4[0] / 2, 30, f'Calibration checkerboard: {COLS} x {ROWS} squares, each {SQUARE_MM} mm.\n'
                'Print at 100% (Actual size). Measure one square and tell Claude if it is not 20 mm.\n'
                'Tape it flat to a stiff board (cardboard / clipboard).', ha='center', fontsize=9)
        pdf.savefig(fig); plt.close(fig)
    # markers
    d = cv2.aruco.getPredefinedDictionary(DICT)
    with PdfPages(os.path.join(OUT, 'markers.pdf')) as pdf:
        for mid in MARKER_IDS:
            img = cv2.aruco.generateImageMarker(d, mid, 600)
            fig, ax = page()
            x0, y0 = (A4[0] - MARKER_MM) / 2, (A4[1] - MARKER_MM) / 2 + 20
            place(ax, img, x0, y0, MARKER_MM, MARKER_MM)
            ax.text(A4[0] / 2, y0 - 15, f'ArUco 4x4_50   ID {mid}', ha='center', fontsize=16)
            ax.text(A4[0] / 2, 40, f'The black square must measure {MARKER_MM} mm side to side.\n'
                    'Print at 100% (Actual size). Keep the white border around it.', ha='center', fontsize=9)
            pdf.savefig(fig); plt.close(fig)
    print(f'Saved {OUT}/checkerboard.pdf and {OUT}/markers.pdf')


if __name__ == '__main__':
    main()
