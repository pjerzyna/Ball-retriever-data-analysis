import cv2 as cv
import numpy as np
import argparse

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

# HSV (OpenCV: H[0..179],S,V[0..255])
cv.createTrackbar("Hmin","mask",35,179,nothing)   # 22
cv.createTrackbar("Hmax","mask",81,179,nothing)   # 60
cv.createTrackbar("Smin","mask",47,255,nothing)   # 18
cv.createTrackbar("Vmin","mask",36,255,nothing)   # 24

while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv.resize(frame, (args.width, args.height)) 
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)  # H, S, V

    hmin = cv.getTrackbarPos("Hmin","mask")
    hmax = cv.getTrackbarPos("Hmax","mask")
    smin = cv.getTrackbarPos("Smin","mask")
    vmin = cv.getTrackbarPos("Vmin","mask")

    lower = np.array([hmin, smin, vmin])
    upper = np.array([hmax, 255, 255])
    mask = cv.inRange(hsv, lower, upper)
    mask = cv.medianBlur(mask, 5)

    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv.contourArea)
        (x,y), r = cv.minEnclosingCircle(c)
        M = cv.moments(c)
        if M["m00"] > 0 and r > 5:
            cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
            cv.circle(frame, (int(x),int(y)), int(r), (0,255,0), 2)
            cv.circle(frame, (cx,cy), 3, (0,0,255), -1)
            cv.putText(frame, f"H:[{hmin},{hmax}] S>={smin} V>={vmin}",
                       (5,20), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv.imshow("frame", frame)
    cv.imshow("mask", mask)

    key = cv.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break

cap.release()
cv.destroyAllWindows()
