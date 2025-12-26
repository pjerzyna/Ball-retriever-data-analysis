import cv2 as cv
import numpy as np
import argparse

# python3 ycbcr_tuning.py --src http://172.20.10.2/stream

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="http://172.20.10.2:80/stream",
                help="Source: laptop camera index (0) / URL MJPEG (http://172.20.10.2:80/stream)")
ap.add_argument("--width", type=int, default=320)
ap.add_argument("--height", type=int, default=240)
args = ap.parse_args()


src = int(args.src) if (args.src.isdigit()) else args.src
cap = cv.VideoCapture(src)
cap.set(cv.CAP_PROP_FRAME_WIDTH,  args.width)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

cv.namedWindow("mask")
def nothing(_): pass

# YCrCb (OpenCV: Y,Cr,Cb ∈ [0..255])
cv.createTrackbar("Ymin", "mask", 127, 255, nothing)   # 37
cv.createTrackbar("Ymax", "mask", 255, 255, nothing)  # 255
cv.createTrackbar("CrMin","mask", 99, 255, nothing)    # 100
cv.createTrackbar("CrMax","mask", 174, 255, nothing)  # 255
cv.createTrackbar("CbMin","mask", 83, 255, nothing)    # 31
cv.createTrackbar("CbMax","mask", 114, 255, nothing)  # 97

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv.resize(frame, (args.width, args.height))
    ycrcb = cv.cvtColor(frame, cv.COLOR_BGR2YCrCb)  # kolejnosc: Y, Cr, Cb

    Ymin = cv.getTrackbarPos("Ymin","mask")
    Ymax = cv.getTrackbarPos("Ymax","mask")
    CrMin = cv.getTrackbarPos("CrMin","mask")
    CrMax = cv.getTrackbarPos("CrMax","mask")
    CbMin = cv.getTrackbarPos("CbMin","mask")
    CbMax = cv.getTrackbarPos("CbMax","mask")

    lower = np.array([Ymin, CrMin, CbMin], dtype=np.uint8)
    upper = np.array([Ymax, CrMax, CbMax], dtype=np.uint8)

    mask = cv.inRange(ycrcb, lower, upper)
    mask = cv.medianBlur(mask, 5)

    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv.contourArea)
        (x, y), r = cv.minEnclosingCircle(c)
        M = cv.moments(c)
        if M["m00"] > 0 and r > 5:
            cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
            cv.circle(frame, (int(x), int(y)), int(r), (0,255,0), 2)
            cv.circle(frame, (cx, cy), 3, (0,0,255), -1)
            cv.putText(
                frame,
                f"Y:[{Ymin},{Ymax}] Cr:[{CrMin},{CrMax}] Cb:[{CbMin},{CbMax}]",
                (5,20), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1
            )

    cv.imshow("frame", frame)
    cv.imshow("mask", mask)

    if (cv.waitKey(1) & 0xFF) == 27:  # ESC
        break

cap.release()
cv.destroyAllWindows()
