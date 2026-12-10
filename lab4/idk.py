import cv2;

cap = cv2.VideoCapture(0);

while True:
    ret, frame = cap.read();

    if not ret:
        print("Camera error")
        break;
    frame[:,:,0] *= 0;
    frame[:,:,1] *= 0;
    cv2.normalize(frame, frame, 0, 255, cv2.NORM_MINMAX);

    cv2.imshow("Mereanificator 2000", frame);
    if cv2.waitKey(1) & 0xFF == ord('q'):
        cap.release();
        cv2.destroyAllWindows();
        break;

