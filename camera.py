import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠 연결 실패")
    raise SystemExit(1)

print("웹캠 연결 성공!")

while True:
    ret, frame = cap.read()

    if not ret:
        print("영상 읽기 실패")
        break

    cv2.imshow("Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()