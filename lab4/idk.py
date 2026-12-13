import cv2;
import time;
import numpy as np;

cap = cv2.VideoCapture(0);


# Границы цветовой маски в формате HSV
# Для начала будем искать зелёные объекты
h_min = 35;
s_min = 80;
v_min = 50;

h_max = 80;
s_max = 255;
v_max = 255;

lower = np.array((h_min, s_min, v_min), np.uint8);
upper = np.array((h_max, s_max, v_max), np.uint8);

t1 = time.time();
i = 0;
while True:
    ret, frame = cap.read();

    if not ret:
        print("Camera error")
        break;
    # преобразование в HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV);
    blur = cv2.GaussianBlur(hsv, (15, 15), 0);
    # маска
    mask = cv2.inRange(blur, lower, upper);
    # поиск контуров
    contours, hierarchy = cv2.findContours(
       mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE);

    tinted = np.where(mask[:,:,None] > 0, frame, frame // 4);

    cv2.drawContours(tinted, contours, -1, (43, 255, 255), 2);


    cv2.imshow("LAB # 4", tinted);
    
    # cv2.imshow("LAB # 4", cv2.bitwise_and(frame, frame, mask=mask));


    # img_fim = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY);
    # for j in range(1000):
    # img_blur = cv2.GaussianBlur(img_fim, (17,17), 0);
    # thresh_otsu, img_otsu = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU);

    # cv2.imshow("Not Mereanificator 2000", frame);
    i += 1;
    key = cv2.waitKey(1) & 0xFF;
    if key == ord('q') or cv2.getWindowProperty("LAB # 4", cv2.WND_PROP_VISIBLE) < 1:
        break;

t2 = time.time();
print(f"Time elapsed: {t2 - t1} s");
print(f"Frames displayed: {i}");
print(f"Average frames per second: {i / (t2 - t1)}");

cap.release();
cv2.destroyAllWindows();

