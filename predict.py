
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time

from collections import deque


    
# 1. 모델 불러오기
    

model = tf.keras.models.load_model(
    "gesture_model_v3.keras"
)

gesture_names = {
    0: "Circle",
    1: "Right",
    2: "Fist",
    3: "Open Hand"
}

CONFIDENCE_THRESHOLD = 0.80

prediction_history = deque(maxlen=3)


    
# 2. 손 관절 정규화
    

def normalize_hand(data):

    points = np.array(data).reshape(21, 3)

    wrist = points[0].copy()

    relative = points - wrist

    scale = np.linalg.norm(
        points[9] - wrist
    )

    if scale < 1e-6:
        scale = 1e-6

    relative = relative / scale

    result = np.concatenate([
        relative.reshape(-1),
        wrist
    ])

    return result.astype(np.float32)


    
# 3. MediaPipe 설정
    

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


    
# 4. 웹캠 연결
    

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠 연결 실패")
    raise SystemExit(1)

sequence = deque(maxlen=30)

start_time = time.monotonic()
last_timestamp = -1

frame_count = 0

current_gesture = "Waiting..."
confidence = 0.0

print("정규화 모델 실시간 인식 시작!")
print("q를 누르면 종료합니다.")


    
# 5. 실시간 손동작 인식
    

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


        # =================================
        # 6. 손 좌표 추출
        # =================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            landmark_data = []

            for landmark in hand:

                landmark_data.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            # 학습과 동일한 정규화 적용
            normalized_data = normalize_hand(
                landmark_data
            )

            sequence.append(normalized_data)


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


            # =================================
            # 7. AI 예측
            # =================================

            if len(sequence) == 30:

                frame_count += 1

                if frame_count % 5 == 0:

                    input_data = np.array(
                        sequence,
                        dtype=np.float32
                    )

                    input_data = np.expand_dims(
                        input_data,
                        axis=0
                    )

                    prediction = model.predict(
                        input_data,
                        verbose=0
                    )

                    confidence = float(
                        np.max(prediction[0])
                    )

                    predicted_class = int(
                        np.argmax(prediction[0])
                    )


                    if confidence >= CONFIDENCE_THRESHOLD:

                        prediction_history.append(
                            predicted_class
                        )

                        if (
                            len(prediction_history) == 3
                            and len(set(prediction_history)) == 1
                        ):

                            current_gesture = gesture_names[
                                predicted_class
                            ]

                    else:

                        prediction_history.clear()

                        current_gesture = "Uncertain"

        else:

            sequence.clear()

            prediction_history.clear()

            current_gesture = "No Hand"

            confidence = 0.0


        # =================================
        # 8. 화면 표시
        # =================================

        cv2.putText(
            frame,
            f"Gesture: {current_gesture}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Sequence: {len(sequence)}/30",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Normalized Gesture Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()

print("실시간 인식 종료")
