import cv2;

cap = cv2.VideoCapture(0);

while True:
    ret, frame = cap.read();

    if not ret:
        print("Camera error")
        break;
    img_fim = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY);
    img_blur = cv2.GaussianBlur(img_fim, (17,17), 0);
    thresh_otsu, img_otsu = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU);

    cv2.imshow("Not Mereanificator 2000", img_otsu);
    key = cv2.waitKey(1) & 0xFF;
    if key == ord('q') or cv2.getWindowProperty("Not Mereanificator 2000", cv2.WND_PROP_VISIBLE) < 1:
        break;

cap.release();
cv2.destroyAllWindows();

