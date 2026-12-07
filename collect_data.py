
import cv2
import mediapipe as mp
import numpy as np
import time
import os
from collections import deque

    
# 1. 기존 데이터 불러오기
    

DATA_FILE = "gesture_data.npz"
BACKUP_FILE = "gesture_data_backup.npz"

if os.path.exists(DATA_FILE):
    saved = np.load(DATA_FILE)
elif os.path.exists(BACKUP_FILE):
    saved = np.load(BACKUP_FILE)
else:
    raise FileNotFoundError("기존 데이터가 없습니다.")

X = list(saved["X"])
y = list(saved["y"])

print("기존 데이터:", len(X))

def show_counts():
    labels, counts = np.unique(y, return_counts=True)

    print("\n현재 데이터 개수")

    for label, count in zip(labels, counts):
        print(f"라벨 {label}: {count}개")

show_counts()


    
# 2. MediaPipe 설정
    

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


    
# 3. 웹캠 연결
    

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠 연결 실패")
    raise SystemExit(1)

sequence = deque(maxlen=30)

record_label = None

start_time = time.monotonic()
last_timestamp = -1


    
# 4. 데이터 수집 안내
    

print("\n데이터 수집 시작")
print("1: 원 그리기")
print("2: 왼쪽 이동")
print("3: 주먹 쥐기")
print("4: 손 펼치기")
print("q: 종료")

print("\n주먹과 손 펼치기는 자세를 먼저 완성한 뒤 키를 누르세요.")


    
# 5. 손동작 데이터 수집
    

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp = max(
            timestamp,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )


        # 손이 인식된 경우
        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            landmark_data = []

            for landmark in hand:

                landmark_data.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])


            # 데이터 수집 중
            if record_label is not None:

                sequence.append(landmark_data)

                if len(sequence) == 30:

                    X.append(
                        np.array(
                            sequence,
                            dtype=np.float32
                        )
                    )

                    y.append(record_label)

                    np.savez_compressed(
                        DATA_FILE,
                        X=np.array(X, dtype=np.float32),
                        y=np.array(y, dtype=np.int64)
                    )

                    print(
                        f"저장 완료: {len(X)}개 / 라벨 {record_label}"
                    )

                    record_label = None

                    sequence.clear()

            # 관절 표시
            for landmark in hand:

                px = int(
                    landmark.x * frame.shape[1]
                )

                py = int(
                    landmark.y * frame.shape[0]
                )

                cv2.circle(
                    frame,
                    (px, py),
                    4,
                    (0, 255, 0),
                    -1
                )

        else:

            if record_label is not None:
                sequence.clear()


        # 화면 안내
        if record_label is None:

            status = "Press 1 / 2 / 3 / 4"

        else:

            status = f"Recording: {len(sequence)}/30"

        cv2.putText(
            frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Total samples: {len(X)}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow(
            "Gesture Data Collection",
            frame
        )


        # 키보드 입력
        key = cv2.waitKey(1) & 0xFF

        if key in [
            ord('1'),
            ord('2'),
            ord('3'),
            ord('4')
        ]:

            if record_label is not None:
                print("현재 수집이 끝난 후 다시 입력하세요.")
                continue

            record_label = int(chr(key)) - 1

            sequence.clear()

            print(
                f"수집 시작! 라벨: {record_label}"
            )

        elif key == ord('q'):

            break


    
# 6. 종료 및 최종 저장
    

cap.release()
cv2.destroyAllWindows()

np.savez_compressed(
    DATA_FILE,
    X=np.array(X, dtype=np.float32),
    y=np.array(y, dtype=np.int64)
)

print("\n최종 데이터 개수:", len(X))

show_counts()

print("\n데이터 저장 완료!")
