import cv2;
import time;
import numpy as np;
import math;

# NOTE: remove later lol
def bepis_print(what, freq):
    if i % freq == 0:
        print(f"\r\033[2K{what}", end="",flush=True);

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

min_area = 350;
max_area = 1225 * 1997;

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
    # фильтровать по размеру
    contours = [c for c in contours if min_area <= cv2.contourArea(c) < max_area]
    # с затемнением
    tinted = np.where(mask[:,:,None] > 0, frame, frame // 4);
    # отобразить контуры объектов
    cv2.drawContours(tinted, contours, -1, (43, 255, 255), 2);

    if len(contours) > 0:
        the_ultimate_contour = max(contours, key=cv2.contourArea);
        x,y,w,h = cv2.boundingRect(the_ultimate_contour);
        cv2.rectangle(tinted, (x,y), (x+w,y+h),
                      (25, 25, 255), 2);
        cv2.putText(tinted, f"({x}; {y}), w={w}, h={h}",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2);

    # вывод изображения на экран
    cv2.imshow("LAB # 4", tinted);
    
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

