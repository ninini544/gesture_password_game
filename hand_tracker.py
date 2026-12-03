from collections import deque
import cv2
import mediapipe as mp
import time

# 손 관절 인식 모델 설정
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

# 손 관절을 연결하는 선
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

cap = cv2.VideoCapture(0)
sequence = deque(maxlen=30)

if not cap.isOpened():
    print("웹캠 연결 실패")
    raise SystemExit(1)

print("손 관절 추적 시작! q를 누르면 종료됩니다.")

start_time = time.monotonic()
last_timestamp = -1

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("영상 읽기 실패")
            break

        # 좌우 반전
        frame = cv2.flip(frame, 1)

        # OpenCV 영상을 MediaPipe 형식으로 변환
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.monotonic() - start_time) * 1000)
        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        # 손 관절 인식
        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        height, width, _ = frame.shape

        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                points = []

                landmark_data = []

                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                    landmark_data.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                sequence.append(landmark_data)

                if len(sequence) == 30:
                    print("LSTM 입력 데이터 준비 완료!")
                    print("데이터 크기:", len(sequence), "x", len(sequence[0]))

                # 관절 사이 선 그리기
                for start, end in connections:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        2
                    )

                # 관절에 점 그리기
                for x, y in points:
                    cv2.circle(
                        frame, (x, y), 5,
                        (0, 0, 255), -1
                    )

        else:
            # 손이 감지되지 않으면 이전 좌표 데이터 초기화
            if sequence:
                sequence.clear()
                print("손 인식 실패! 저장된 좌표 초기화")

        cv2.imshow("Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()