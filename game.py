import pygame
import sys
import pygame
import sys
import time

pygame.init()

# 화면 설정
WIDTH, HEIGHT = 800, 500
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Gesture Password Game")

# 색상
BG = (32, 37, 46)
WHITE = (255, 255, 255)
GRAY = (180, 190, 200)
BUTTON = (65, 75, 90)
GREEN = (80, 200, 120)

# 글꼴
font = pygame.font.SysFont("malgungothic", 36)
small_font = pygame.font.SysFont("malgungothic", 22)

# 게임 상태
game_state = "start"
level = 1

# 단계별 암호
passwords = {
    1: ["원 그리기"],
    2: ["원 그리기", "오른쪽 이동"],
    3: ["원 그리기", "오른쪽 이동", "주먹 쥐기"]
}

# 키보드 입력에 대응하는 손동작
key_to_gesture = {
    pygame.K_1: "원 그리기",
    pygame.K_2: "오른쪽 이동",
    pygame.K_3: "주먹 쥐기"
}

fail_count = 0
lock_until = 0

start_button = pygame.Rect(300, 300, 200, 60)
clock = pygame.time.Clock()
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if game_state == "start" and start_button.collidepoint(event.pos):
                game_state = "playing"
                level = 1
                input_sequence = []
                message = "암호를 입력하세요."

        elif event.type == pygame.KEYDOWN:
            if game_state == "playing" and event.key in key_to_gesture:

                # 입력 제한 중이면 키보드 입력 무시
                if time.monotonic() < lock_until:
                    continue

                gesture = key_to_gesture[event.key]
                expected = passwords[level]

                input_sequence.append(gesture)

                # 암호 입력 실패
                if input_sequence != expected[:len(input_sequence)]:
                    fail_count += 1
                    input_sequence = []

                    if fail_count >= 3:
                        lock_until = time.monotonic() + 30
                        fail_count = 0
                        message = "3회 연속 실패! 30초 입력 제한"
                    else:
                        message = "암호 입력 실패! 다시 입력하세요."

                # 현재 단계 암호 입력 성공
                elif len(input_sequence) == len(expected):
                    fail_count = 0

                    if level == 3:
                        game_state = "success"
                        message = "암호 해독 성공!"
                    else:
                        level += 1
                        input_sequence = []
                        message = "단계 통과! 다음 암호를 입력하세요."
    # 화면 표시
    screen.fill(BG)

    if game_state == "start":
        title = font.render("손동작 암호 해독 게임", True, WHITE)
        screen.blit(title, title.get_rect(center=(400, 150)))

        info = small_font.render(
            "손동작으로 3단계 암호를 해독하세요", True, GRAY
        )
        screen.blit(info, info.get_rect(center=(400, 220)))

        pygame.draw.rect(
            screen, BUTTON, start_button, border_radius=10
        )

        button_text = small_font.render("게임 시작", True, WHITE)
        screen.blit(
            button_text,
            button_text.get_rect(center=start_button.center)
        )

    elif game_state == "playing":
        title = font.render(f"LEVEL {level} / 3", True, WHITE)
        screen.blit(title, title.get_rect(center=(400, 80)))

        password_text = " → ".join(passwords[level])
        text = small_font.render(password_text, True, WHITE)
        screen.blit(text, text.get_rect(center=(400, 180)))

        progress = small_font.render(
            f"입력 진행: {len(input_sequence)} / {len(passwords[level])}",
            True, GRAY
        )
        screen.blit(progress, progress.get_rect(center=(400, 250)))

        message_text = small_font.render(message, True, GREEN)
        screen.blit(message_text, message_text.get_rect(center=(400, 320)))

               # 연속 실패 횟수 표시
        fail_text = small_font.render(
            f"연속 실패: {fail_count} / 3",
            True, GRAY
        )
        screen.blit(
            fail_text,
            fail_text.get_rect(center=(400, 370))
        )

        # 입력 제한 시간 표시
        remaining = max(0, int(lock_until - time.monotonic() + 0.999))

        if remaining > 0:
            lock_text = small_font.render(
                f"입력 제한 중: {remaining}초 남음",
                True, (255, 100, 100)
            )
            screen.blit(
                lock_text,
                lock_text.get_rect(center=(400, 420))
            )
        else:
            guide = small_font.render(
                "키보드 1: 원 / 2: 오른쪽 / 3: 주먹",
                True, GRAY
            )
            screen.blit(
                guide,
                guide.get_rect(center=(400, 420))
            )

    elif game_state == "success":
        title = font.render("암호 해독 성공!", True, GREEN)
        screen.blit(title, title.get_rect(center=(400, 220)))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()