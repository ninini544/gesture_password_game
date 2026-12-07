
import numpy as np
import matplotlib.pyplot as plt

# 원본 데이터 불러오기
data = np.load("gesture_data.npz")
X = data["X"]
y = data["y"]

# 주먹 데이터 번호
fist_indices = np.where(y == 2)[0]

# 관절 연결
connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

position = 0
delete_indices = []

fig, ax = plt.subplots(figsize=(7,7))

def draw():
    ax.clear()

    idx = fist_indices[position]
    frame = X[idx][15].reshape(21,3)

    for start, end in connections:
        ax.plot(
            [frame[start,0],frame[end,0]],
            [frame[start,1],frame[end,1]],
            'b-'
        )

    ax.scatter(
        frame[:,0],frame[:,1],
        c='red',s=25
    )

    ax.invert_yaxis()
    ax.set_aspect("equal")

    ax.set_title(
        f"FIST {position+1}/{len(fist_indices)} "
        f"| Original #{idx}\n"
        "K: Keep    D: Delete    Q: Finish"
    )

    fig.canvas.draw_idle()

def on_key(event):
    global position

    if event.key == 'k':
        position += 1

    elif event.key == 'd':
        idx = fist_indices[position]
        delete_indices.append(idx)
        print("삭제 예정:", idx)
        position += 1

    elif event.key == 'q':
        finish()
        return

    if position >= len(fist_indices):
        finish()
    else:
        draw()

def finish():
    remaining = np.ones(len(y), dtype=bool)
    remaining[delete_indices] = False

    np.savez_compressed(
        "gesture_data_reviewed.npz",
        X=X[remaining],
        y=y[remaining]
    )

    print("\n검사 완료!")
    print("삭제 예정:", len(delete_indices))
    print("남은 주먹 데이터:", np.sum(y[remaining] == 2))
    print("새 파일: gesture_data_reviewed.npz")

    plt.close(fig)

fig.canvas.mpl_connect('key_press_event', on_key)

draw()
plt.show()
