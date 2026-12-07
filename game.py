
import pygame
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time
import json
import os
import sys
import math

from collections import deque


    
# 1. AI 모델 및 기본 설정
    

MODEL_FILE = "gesture_model_v5.keras"
PASSWORD_FILE = "password.json"

model = tf.keras.models.load_model(MODEL_FILE)

GESTURES = {
    0: "원 그리기",
    1: "왼쪽 이동",
    2: "주먹 쥐기",
    3: "손 펼치기"
}

OPEN_THRESHOLD = 0.79
NORMAL_THRESHOLD = 0.80
FIST_THRESHOLD = 0.80

STABLE_COUNT = 6

PREPARE_TIME = 1.5

GESTURE_GAP = 3.0

PASSWORD_LENGTH = 3

GAME_PASSWORDS = {
    1: [0],
    2: [0, 1],
    3: [0, 1, 2]
}

print("v5 모델 로딩 완료!")


    
# 2. 비밀번호 저장 및 불러오기
    

def save_password(value):

    data = {
        "password": list(value)
    }

    with open(
        PASSWORD_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("비밀번호 저장 완료!")


def load_password():

    if not os.path.exists(PASSWORD_FILE):
        return None

    try:

        with open(
            PASSWORD_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        saved = data.get("password")

        if (
            isinstance(saved, list)
            and len(saved) == PASSWORD_LENGTH
            and all(
                type(x) is int and x in [0, 1, 2]
                for x in saved
            )
        ):

            return saved

    except (OSError, ValueError, TypeError):

        print("비밀번호 파일 읽기 오류")

    return None


password = load_password()


    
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


    
# 4. 손 관절 좌표 정규화
    

def normalize_hand(data):

    normalized = []

    for frame in data:

        points = frame.reshape(21, 3)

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

        normalized.append(result)

    return np.array(
        normalized,
        dtype=np.float32
    )


def check_hand_shape(hand_landmarks):

    # MediaPipe 손 관절의 2차원 좌표로 손가락이 펴졌는지 확인
    points = np.array(
        [[landmark.x, landmark.y] for landmark in hand_landmarks],
        dtype=np.float32
    )

    if points.shape != (21, 2):
        return False, False

    def joint_angle(a, b, c):
        ba = a - b
        bc = c - b
        denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

        if denominator < 1e-6:
            return 0.0

        cosine = np.dot(ba, bc) / denominator
        cosine = np.clip(cosine, -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))

    # 검지, 중지, 약지, 소지의 PIP 관절 각도
    finger_joints = [
        (5, 6, 7),
        (9, 10, 11),
        (13, 14, 15),
        (17, 18, 19)
    ]

    extended_count = 0
    folded_count = 0

    for mcp, pip, dip in finger_joints:
        angle = joint_angle(
            points[mcp],
            points[pip],
            points[dip]
        )

        if angle >= 150:
            extended_count += 1
        elif angle <= 145:
            folded_count += 1

    # 손바닥은 네 손가락 중 최소 세 개가 펴지고 접힌 손가락이 없어야 함
    is_open = (
        extended_count >= 4
        and folded_count == 0
    )

    # 주먹은 네 손가락 중 최소 세 개가 접히고 펴진 손가락이 없어야 함
    is_fist = (
        folded_count >= 3
        and extended_count == 0
    )

    return is_open, is_fist


    
# 5. Pygame 설정
    

pygame.init()

WIDTH = 800
HEIGHT = 550

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT)
)

pygame.display.set_caption(
    "Gesture Password Game"
)

BG = (32, 37, 46)
WHITE = (255, 255, 255)
GRAY = (180, 190, 200)
GREEN = (70, 210, 130)
RED = (240, 85, 85)
BLUE = (70, 175, 255)
YELLOW = (255, 190, 70)

BUTTON = (65, 75, 90)
DARK_GREEN = (25, 90, 60)
DARK_RED = (105, 35, 40)

font = pygame.font.SysFont(
    "malgungothic", 36
)

small_font = pygame.font.SysFont(
    "malgungothic", 22
)

result_font = pygame.font.SysFont(
    "malgungothic", 30
)

large_font = pygame.font.SysFont(
    "malgungothic", 44
)

clock = pygame.time.Clock()


    
# 6. 게임 상태 변수
    

game_state = "menu"

# waiting_open / countdown / collecting_gesture
input_mode = "waiting_open"

input_sequence = []
new_password = []

fail_count = 0
lock_until = 0

level = 1

message = "메뉴를 선택하세요."

feedback_text = ""
feedback_color = GREEN
feedback_background = DARK_GREEN
feedback_until = 0

last_gesture = "-"
last_confidence = 0.0

countdown_until = 0


    
# 7. AI 인식 변수
    

sequence = deque(maxlen=30)

prediction_history = deque(
    maxlen=STABLE_COUNT
)

predicted_class = -1
confidence = 0.0

probabilities = np.zeros(
    4,
    dtype=np.float32
)

start_time = time.monotonic()
last_timestamp = -1


    
# 8. 버튼 설정
    

start_button = pygame.Rect(
    275, 170, 250, 55
)

register_button = pygame.Rect(
    275, 250, 250, 55
)

change_button = pygame.Rect(
    275, 330, 250, 55
)

back_button = pygame.Rect(
    20, 20, 140, 50
)

menu_button = pygame.Rect(
    275, 370, 250, 55
)


    
# 9. 공통 함수
    

def clear_frames():

    sequence.clear()
    prediction_history.clear()


def reset_input():

    global input_mode
    global countdown_until

    input_mode = "waiting_open"
    countdown_until = 0

    clear_frames()


def show_feedback(
    text,
    color=GREEN,
    background=DARK_GREEN
):

    global feedback_text
    global feedback_color
    global feedback_background
    global feedback_until

    feedback_text = text
    feedback_color = color
    feedback_background = background

    feedback_until = (
        time.monotonic() + 1.2
    )


def draw_text(
    text,
    font_obj,
    color,
    y
):

    rendered = font_obj.render(
        text,
        True,
        color
    )

    screen.blit(
        rendered,
        rendered.get_rect(
            center=(WIDTH // 2, y)
        )
    )


def draw_button(text, rect):

    pygame.draw.rect(
        screen,
        BUTTON,
        rect,
        border_radius=10
    )

    rendered = small_font.render(
        text,
        True,
        WHITE
    )

    screen.blit(
        rendered,
        rendered.get_rect(
            center=rect.center
        )
    )


    
# 10. 화면 상태 전환
    

def enter_state(state):

    global game_state
    global input_sequence
    global new_password
    global fail_count
    global lock_until
    global message
    global level

    game_state = state

    input_sequence = []
    new_password = []

    fail_count = 0
    lock_until = 0

    level = 1

    clear_frames()
    reset_input()

    if state == "register":

        message = "새 비밀번호를 등록하세요."

    elif state == "verify_login":

        message = "게임 입장 비밀번호를 입력하세요."

    elif state == "verify_change":

        message = "기존 비밀번호를 입력하세요."

    elif state == "change":

        message = "새 비밀번호를 입력하세요."

    elif state == "playing":

        message = "손을 펼쳐 입력을 준비하세요."


    
# 11. 손 펼치기 인식 후 1.5초 대기
    

def activate_gesture_mode():

    global input_mode
    global countdown_until
    global message

    clear_frames()

    input_mode = "countdown"

    countdown_until = (
        time.monotonic() + PREPARE_TIME
    )

    message = "잠시 후 입력이 시작됩니다."

    show_feedback(
        "손동작 인식 완료!",
        BLUE,
        (30, 65, 110)
    )

    print("손 펼치기 인식! 1.5초 준비 시작")

def start_gesture_gap():

    global input_mode
    global countdown_until
    global message

    clear_frames()

    input_mode = "gesture_gap"

    countdown_until = (
        time.monotonic() + GESTURE_GAP
    )

    message = "다음 동작을 준비하세요."
    
# 12. 카운트다운 진행
    

def update_countdown():

    global input_mode
    global message

    if input_mode not in ["countdown", "gesture_gap"]:
        return

    if time.monotonic() >= countdown_until:

        previous_mode = input_mode

        input_mode = "collecting_gesture"

        clear_frames()

        message = "입력"

        if previous_mode == "countdown":
            show_feedback(
                "입력",
                GREEN,
                DARK_GREEN
            )

        print("입력 시작!")


def get_countdown():

    remaining = max(
        0,
        countdown_until - time.monotonic()
    )

    return max(
        1,
        math.ceil(remaining)
    )


    
# 13. 비밀번호 등록
    

def register_gesture(gesture_class):

    global new_password
    global password
    global game_state
    global message

    new_password.append(gesture_class)

    print(
        "등록:",
        GESTURES[gesture_class],
        new_password
    )

    if len(new_password) == PASSWORD_LENGTH:

        save_password(new_password)

        password = new_password.copy()

        game_state = "saved"

        message = "비밀번호 등록 완료!"

        show_feedback(
            "비밀번호 등록 성공!"
        )

    else:

        message = (
            f"비밀번호 등록 {len(new_password)}/3"
        )

        show_feedback(
            f"{len(new_password)}번째 입력 성공!"
        )

    reset_input()


    
# 14. 비밀번호 인증
    

def verify_password(gesture_class, purpose):

    global input_sequence
    global game_state
    global message

    if password is None:
        return

    index = len(input_sequence)

    if gesture_class != password[index]:

        input_sequence = []

        show_feedback(
            "비밀번호가 틀렸습니다!",
            RED,
            DARK_RED
        )

        message = "비밀번호를 다시 입력하세요."

        reset_input()

        return

    input_sequence.append(gesture_class)

    show_feedback(
        f"{len(input_sequence)}/3 인증 성공!"
    )

    if len(input_sequence) == PASSWORD_LENGTH:

        input_sequence = []

        if purpose == "login":

            enter_state("playing")

            level = 1

            message = "비밀번호 인증 성공! LEVEL 1"

            show_feedback(
                "게임 입장 성공!"
            )

        elif purpose == "change":

            enter_state("change")

            message = "새 비밀번호를 입력하세요."

            show_feedback(
                "기존 비밀번호 인증 성공!"
            )

    else:

        message = (
            f"비밀번호 인증: {len(input_sequence)}/3"
        )

        reset_input()


    
# 15. 비밀번호 변경
    

def change_password(gesture_class):

    global new_password
    global password
    global game_state
    global message

    new_password.append(gesture_class)

    show_feedback(
        f"새 비밀번호 {len(new_password)}/3"
    )

    if len(new_password) == PASSWORD_LENGTH:

        save_password(new_password)

        password = new_password.copy()

        game_state = "saved"

        message = "비밀번호 변경 완료!"

        show_feedback(
            "비밀번호 변경 성공!"
        )

    else:

        message = (
            f"새 비밀번호 입력: {len(new_password)}/3"
        )

    reset_input()


    
# 16. 기존 3단계 게임
    

def process_game_gesture(gesture_class):

    global input_sequence
    global level
    global game_state
    global message
    global fail_count
    global lock_until

    expected = GAME_PASSWORDS[level]

    index = len(input_sequence)

    if gesture_class != expected[index]:

        input_sequence = []

        fail_count += 1

        show_feedback(
            "암호 입력 실패!",
            RED,
            DARK_RED
        )

        message = (
            f"LEVEL {level}에서 다시 입력하세요."
        )

        reset_input()

        if fail_count >= 3:

            lock_until = time.monotonic() + 30

            fail_count = 0

            message = "3회 실패! 30초 입력 제한"

        return

    input_sequence.append(gesture_class)

    fail_count = 0

    show_feedback(
        f"입력 성공! {GESTURES[gesture_class]}"
    )

    if len(input_sequence) == len(expected):

        input_sequence = []

        if level == 3:

            game_state = "success"

            message = "모든 단계 통과!"

            show_feedback(
                "암호 해독 성공!"
            )

            return

        level += 1

        message = f"LEVEL {level} 진입!"

        print("다음 단계:", level)

        # 다음 라운드는 손바닥 펼치기로 시작
        reset_input()

    else:

        message = (
            f"LEVEL {level}: "
            f"{len(input_sequence)}/{len(expected)} 입력 완료"
        )

        # 같은 라운드의 다음 동작은 자동 대기
        start_gesture_gap()


    
# 17. 입력 동작 분기
    

def process_gesture(gesture_class):

    if gesture_class not in [0, 1, 2]:
        return

    if game_state == "register":

        register_gesture(gesture_class)

    elif game_state == "verify_login":

        verify_password(
            gesture_class,
            "login"
        )

    elif game_state == "verify_change":

        verify_password(
            gesture_class,
            "change"
        )

    elif game_state == "change":

        change_password(gesture_class)

    elif game_state == "playing":

        process_game_gesture(gesture_class)


    
# 18. AI 예측 판정
    

def update_prediction(predicted, score, hand_landmarks):

    if game_state not in [
        "register",
        "verify_login",
        "verify_change",
        "change",
        "playing"
    ]:
        return

    if (
        game_state == "playing"
        and time.monotonic() < lock_until
    ):
        prediction_history.clear()
        return

    # 준비 카운트다운 중에는 손동작을 입력받지 않음
    if input_mode in ["countdown", "gesture_gap"]:
        prediction_history.clear()
        return

    is_open, is_fist = check_hand_shape(hand_landmarks)
    candidate = -1

    # 손바닥 펼치기: AI 예측과 실제 관절 모양이 모두 맞아야 인정
    if input_mode == "waiting_open":
        if (
            predicted == 3
            and score >= OPEN_THRESHOLD
            and is_open
        ):
            candidate = 3
        else:
            prediction_history.clear()

    # 게임 동작 입력
    elif input_mode == "collecting_gesture":

        # 주먹: AI가 주먹으로 예측하고 관절도 접힌 모양일 때만 인정
        if (
            predicted == 2
            and score >= FIST_THRESHOLD
            and is_fist
        ):
            candidate = 2

        # 원 그리기와     쪽 이동은 기존 AI 기준 유지
        elif (
            predicted in [0, 1]
            and score >= NORMAL_THRESHOLD
        ):
            candidate = predicted

        else:
            prediction_history.clear()

    if candidate != -1:
        prediction_history.append(candidate)

    # 연속 6회 같은 동작이 확인되면 입력 처리
    if len(prediction_history) == STABLE_COUNT:
        if len(set(prediction_history)) == 1:
            stable_class = prediction_history[-1]
            prediction_history.clear()

            if input_mode == "waiting_open":
                if stable_class == 3:
                    activate_gesture_mode()

            elif input_mode == "collecting_gesture":
                if stable_class in [0, 1, 2]:
                    process_gesture(stable_class)


    
# 19. 입력 상태 표시
    

def draw_input_status():

    if input_mode == "waiting_open":

        pygame.draw.rect(
            screen,
            (30, 65, 110),
            (80, 310, 640, 85),
            border_radius=12
        )

        draw_text(
            "손바닥을 펼쳐주세요",
            result_font,
            BLUE,
            352
        )

    elif input_mode == "gesture_gap":

        pygame.draw.rect(
            screen,
            (30, 65, 110),
            (80, 310, 640, 85),
            border_radius=12
        )

        draw_text(
            f"다음 동작까지 {get_countdown()}초",
            result_font,
            BLUE,
            352
        )

    elif input_mode == "countdown":

        remaining = get_countdown()

        pygame.draw.rect(
            screen,
            (30, 65, 110),
            (80, 310, 640, 85),
            border_radius=12
        )

        draw_text(
            f"입력 시작까지 {remaining}초",
            result_font,
            BLUE,
            352
        )

    else:

        pygame.draw.rect(
            screen,
            DARK_GREEN,
            (80, 310, 640, 85),
            border_radius=12
        )

        draw_text(
            "입력",
            result_font,
            GREEN,
            352
        )


    
# 20. 웹캠 연결
    

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("웹캠 연결 실패")

    pygame.quit()

    raise SystemExit(1)


    
# 21. 메인 실행
    

running = True

try:

    with HandLandmarker.create_from_options(options) as landmarker:

        while running:

            # 웹캠 영상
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

            # 손 인식
            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                landmark_data = []

                for landmark in hand:

                    landmark_data.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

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

                sequence.append(landmark_data)

                if len(sequence) == 30:

                    input_data = np.array(
                        sequence,
                        dtype=np.float32
                    )

                    input_data = normalize_hand(
                        input_data
                    )

                    input_data = np.expand_dims(
                        input_data,
                        axis=0
                    )

                    prediction = model.predict(
                        input_data,
                        verbose=0
                    )

                    probabilities = prediction[0]

                    predicted_class = int(
                        np.argmax(probabilities)
                    )

                    confidence = float(
                        probabilities[predicted_class]
                    )

                    last_gesture = GESTURES[predicted_class]
                    last_confidence = confidence

                    update_prediction(
                        predicted_class,
                        confidence,
                        hand
                    )

            else:

                clear_frames()

                predicted_class = -1
                confidence = 0.0

                probabilities = np.zeros(
                    4,
                    dtype=np.float32
                )

            # 카운트다운은 손 인식과 별개로 진행
            update_countdown()

            # 입력 제한 해제
            if (
                lock_until > 0
                and time.monotonic() >= lock_until
            ):

                lock_until = 0

                reset_input()

                message = "제한 해제! 손을 펼쳐주세요."

                show_feedback(
                    "입력 제한 해제!",
                    BLUE,
                    (30, 65, 110)
                )

            # 카메라 진단
            cv2.putText(
                frame,
                f"Gesture ID: {predicted_class}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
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
                f"Frames: {len(sequence)}/30",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Gesture Camera",
                frame
            )

            # ==================================
            # Pygame 이벤트
            # ==================================

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    running = False

                elif event.type == pygame.MOUSEBUTTONDOWN:

                    if game_state == "menu":

                        if start_button.collidepoint(event.pos):

                            if password is not None:

                                enter_state("verify_login")

                            else:

                                message = "먼저 비밀번호를 등록하세요."

                        elif register_button.collidepoint(event.pos):

                            enter_state("register")

                        elif change_button.collidepoint(event.pos):

                            if password is not None:

                                enter_state("verify_change")

                            else:

                                message = "등록된 비밀번호가 없습니다."

                    elif game_state in [
                        "register",
                        "verify_login",
                        "verify_change",
                        "change",
                        "playing"
                    ]:

                        if back_button.collidepoint(event.pos):

                            enter_state("menu")

                    elif game_state in [
                        "saved",
                        "success"
                    ]:

                        if menu_button.collidepoint(event.pos):

                            enter_state("menu")

                elif event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:

                        if game_state != "menu":

                            enter_state("menu")

                        else:

                            running = False

            # ==================================
            # 화면 출력
            # ==================================

            screen.fill(BG)

            # 메인 메뉴
            if game_state == "menu":

                draw_text(
                    "손동작 암호 해독 게임",
                    font,
                    WHITE,
                    90
                )

                draw_text(
                    "비밀번호 상태: " + (
                        "등록 완료"
                        if password is not None
                        else "미등록"
                    ),
                    small_font,
                    GREEN if password is not None else YELLOW,
                    125
                )

                draw_button(
                    "게임 시작",
                    start_button
                )

                draw_button(
                    "비밀번호 등록",
                    register_button
                )

                draw_button(
                    "비밀번호 변경",
                    change_button
                )

                draw_text(
                    message,
                    small_font,
                    YELLOW,
                    440
                )

            # 등록 / 인증 / 변경 화면
            elif game_state in [
                "register",
                "verify_login",
                "verify_change",
                "change"
            ]:

                draw_button(
                    "뒤로가기",
                    back_button
                )

                if game_state == "register":

                    title = "비밀번호 등록"
                    current = new_password
                    instruction = "새로운 동작 3개를 입력하세요."

                elif game_state == "verify_login":

                    title = "게임 입장 인증"
                    current = input_sequence
                    instruction = "등록한 비밀번호를 입력하세요."

                elif game_state == "verify_change":

                    title = "기존 비밀번호 확인"
                    current = input_sequence
                    instruction = "기존 비밀번호를 입력하세요."

                else:

                    title = "새 비밀번호 설정"
                    current = new_password
                    instruction = "새로운 동작 3개를 입력하세요."

                draw_text(
                    title,
                    font,
                    WHITE,
                    90
                )

                draw_text(
                    instruction,
                    small_font,
                    GRAY,
                    155
                )

                draw_text(
                    f"입력 진행: {len(current)} / 3",
                    small_font,
                    WHITE,
                    205
                )

                # 입력 진행 표시
                for i in range(3):

                    x = 220 + i * 180

                    color = (
                        GREEN
                        if i < len(current)
                        else (75, 85, 100)
                    )

                    pygame.draw.circle(
                        screen,
                        color,
                        (x, 240),
                        20
                    )

                    if i < len(current):

                        label = small_font.render(
                            GESTURES[current[i]],
                            True,
                            WHITE
                        )

                        screen.blit(
                            label,
                            label.get_rect(
                                center=(x, 275)
                            )
                        )

                if time.monotonic() < feedback_until:

                    pygame.draw.rect(
                        screen,
                        feedback_background,
                        (80, 310, 640, 85),
                        border_radius=12
                    )

                    draw_text(
                        feedback_text,
                        result_font,
                        feedback_color,
                        352
                    )

                else:

                    draw_input_status()

                draw_text(
                    "손 펼치기 → 1.5초 준비 → 동작 입력",
                    small_font,
                    GRAY,
                    425
                )

                draw_text(
                    f"최근 인식: {last_gesture} ({last_confidence:.0%})",
                    small_font,
                    GRAY,
                    475
                )

            # 기존 3단계 게임
            elif game_state == "playing":

                expected = GAME_PASSWORDS[level]

                draw_button(
                    "뒤로가기",
                    back_button
                )

                draw_text(
                    f"LEVEL {level} / 3",
                    font,
                    WHITE,
                    90
                )

                password_text = " → ".join(
                    GESTURES[x] for x in expected
                )

                draw_text(
                    password_text,
                    small_font,
                    WHITE,
                    160
                )

                draw_text(
                    f"입력 진행: {len(input_sequence)} / {len(expected)}",
                    small_font,
                    GRAY,
                    215
                )

                progress = (
                    len(input_sequence) / len(expected)
                )

                pygame.draw.rect(
                    screen,
                    (75, 85, 100),
                    (150, 245, 500, 12),
                    border_radius=6
                )

                pygame.draw.rect(
                    screen,
                    GREEN,
                    (150, 245, int(500 * progress), 12),
                    border_radius=6
                )

                if time.monotonic() < feedback_until:

                    pygame.draw.rect(
                        screen,
                        feedback_background,
                        (80, 310, 640, 85),
                        border_radius=12
                    )

                    draw_text(
                        feedback_text,
                        result_font,
                        feedback_color,
                        352
                    )

                else:

                    draw_input_status()

                draw_text(
                    f"최근 인식: {last_gesture} ({last_confidence:.0%})",
                    small_font,
                    GRAY,
                    425
                )

                draw_text(
                    f"연속 실패: {fail_count}/3",
                    small_font,
                    GRAY,
                    475
                )

                remaining = max(
                    0,
                    int(lock_until - time.monotonic() + 0.999)
                )

                if remaining > 0:

                    draw_text(
                        f"입력 제한: {remaining}초",
                        small_font,
                        RED,
                        515
                    )

            # 비밀번호 저장 완료
            elif game_state == "saved":

                draw_text(
                    "비밀번호 저장 완료!",
                    font,
                    GREEN,
                    190
                )

                draw_text(
                    message,
                    small_font,
                    WHITE,
                    255
                )

                draw_button(
                    "메뉴로 돌아가기",
                    menu_button
                )

            # 게임 성공
            elif game_state == "success":

                draw_text(
                    "암호 해독 성공!",
                    font,
                    GREEN,
                    190
                )

                draw_text(
                    "LEVEL 1, 2, 3 모두 통과했습니다.",
                    small_font,
                    WHITE,
                    255
                )

                draw_button(
                    "메뉴로 돌아가기",
                    menu_button
                )

            pygame.display.flip()

            clock.tick(60)

            if cv2.waitKey(1) & 0xFF == ord('q'):

                running = False


finally:

    cap.release()

    cv2.destroyAllWindows()

    pygame.quit()

    sys.exit()
