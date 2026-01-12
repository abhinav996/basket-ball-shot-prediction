import cv2
import cvzone
from cvzone.ColorModule import ColorFinder
import numpy as np
import math

cap = cv2.VideoCapture('Videos/vid (4).mp4')

color_finder = ColorFinder(False)
hsvVals = {
    'hmin': 8, 'smin': 124, 'vmin': 13,
    'hmax': 24, 'smax': 255, 'vmax': 255
}

posX, posY = [], []
MAX_FRAMES = 10
predict_line_y = 593
x_range = (300, 430)

paused = False
prediction = False

while True:

    if not paused:
        success, img = cap.read()
        if not success:
            break

        img = img[0:900, :]
        img_result = img.copy()

        # Color Detection
        img_color, mask = color_finder.update(img, hsvVals)
        img_contour, contours = cvzone.findContours(img, mask, minArea=200)

        # Track object center
        if contours:
            cx, cy = contours[0]['center']
            posX.append(cx)
            posY.append(cy)

        # Pause after fixed observation window
        if len(posX) >= MAX_FRAMES:
            paused = True

        if len(posX) >= 3:
            a, b, c = np.polyfit(posX, posY, 2)

            # Draw tracked points
            for i in range(len(posX)):
                cv2.circle(img_result, (posX[i], posY[i]), 8, (0, 255, 0), cv2.FILLED)
                if i > 0:
                    cv2.line(
                        img_result,
                        (posX[i - 1], posY[i - 1]),
                        (posX[i], posY[i]),
                        (0, 255, 0), 2
                    )

            for x in range(0, 1300, 5):
                y = int(a * x ** 2 + b * x + c)
                cv2.circle(img_result, (x, y), 2, (255, 0, 255), cv2.FILLED)

            try:
                c_adj = c - predict_line_y
                disc = b ** 2 - 4 * a * c_adj
                if disc >= 0:
                    x_hit = int((-b - math.sqrt(disc)) / (2 * a))
                    prediction = x_range[0] < x_hit < x_range[1]
            except:
                prediction = False

        label = "Basket" if prediction else "No Basket"
        color = (0, 200, 0) if prediction else (0, 0, 200)

        cvzone.putTextRect(
            img_result, label, (50, 150),
            scale=4, thickness=5, colorR=color, offset=20
        )

        cv2.line(
            img_result,
            (x_range[0], predict_line_y),
            (x_range[1], predict_line_y),
            (255, 0, 255), 8
        )

        img_result = cv2.resize(img_result, (0, 0), None, 0.7, 0.7)
        cv2.imshow("Prediction", img_result)

    key = cv2.waitKey(100) & 0xFF

    if key == ord('s'):
        paused = False
        posX.clear()
        posY.clear()
        prediction = False

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
