import cv2;
import time;
import numpy as np;

cap = cv2.VideoCapture(0);

t1 = time.time();
i = 0;
while True:
    ret, frame = cap.read();

    if not ret:
        print("Camera error")
        break;
    img_fim = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY);
    img_blur = cv2.GaussianBlur(img_fim, (17,17), 0);
    thresh_otsu, img_otsu = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU);

    cv2.imshow("Not Mereanificator 2000", frame);
    i += 1;
    key = cv2.waitKey(1) & 0xFF;
    if key == ord('q') or cv2.getWindowProperty("Not Mereanificator 2000", cv2.WND_PROP_VISIBLE) < 1:
        break;

t2 = time.time();
print(f"Time elapsed: {t2 - t1} s");
print(f"Frames displayed: {i}");
print(f"Average frames per second: {i / (t2 - t1)}");

cap.release();
cv2.destroyAllWindows();

