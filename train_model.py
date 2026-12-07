
import os
import random
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)


    
# 1. 기본 설정
    

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_FILE = "gesture_data_reviewed.npz"
MODEL_FILE = "gesture_model_v5.keras"

gesture_names = {
    0: "원 그리기",
    1: "왼쪽 이동",
    2: "주먹 쥐기",
    3: "손 펼치기"
}


    
# 2. 데이터 불러오기
    

data = np.load(DATA_FILE)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)

print("전체 데이터:", X.shape)
print("전체 라벨:", y.shape)

if X.shape[1:] != (30, 63):
    raise ValueError("원본 데이터 형태가 올바르지 않습니다.")

if not np.all(np.isfinite(X)):
    raise ValueError("데이터에 잘못된 값이 있습니다.")


    
# 3. 동작별 데이터 개수
    

print("\n===== 데이터 개수 =====")

for label in range(4):

    count = np.sum(y == label)

    print(gesture_names[label], ":", count)


    
# 4. 손 좌표 정규화
    

def normalize_hand(sample):

    normalized = []

    for frame in sample:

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


print("\n===== 좌표 정규화 =====")

X_normalized = np.array([
    normalize_hand(sample)
    for sample in X
], dtype=np.float32)

print("정규화 데이터:", X_normalized.shape)


    
# 5. 데이터 분할
    

rng = np.random.default_rng(SEED)

train_idx = []
val_idx = []
test_idx = []

for label in range(4):

    indices = np.where(y == label)[0]

    rng.shuffle(indices)

    n = len(indices)

    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_idx.extend(indices[:train_end])
    val_idx.extend(indices[train_end:val_end])
    test_idx.extend(indices[val_end:])


train_idx = np.array(train_idx)
val_idx = np.array(val_idx)
test_idx = np.array(test_idx)

rng.shuffle(train_idx)
rng.shuffle(val_idx)
rng.shuffle(test_idx)

X_train = X_normalized[train_idx]
y_train = y[train_idx]

X_val = X_normalized[val_idx]
y_val = y[val_idx]

X_test = X_normalized[test_idx]
y_test = y[test_idx]


print("\n===== 데이터 분할 =====")

print("학습:", X_train.shape)
print("검증:", X_val.shape)
print("테스트:", X_test.shape)


    
# 6. 클래스 가중치 계산
    

class_counts = np.bincount(
    y_train,
    minlength=4
)

total = len(y_train)

class_weights = {}

for label in range(4):

    class_weights[label] = (
        total / (4 * class_counts[label])
    )

print("\n===== 클래스 가중치 =====")

for label in range(4):

    print(
        gesture_names[label],
        ":",
        round(class_weights[label], 3)
    )


    
# 7. LSTM 모델 구성
    

model = models.Sequential([

    layers.Input(shape=(30, 66)),

    layers.LSTM(
        64,
        return_sequences=False
    ),

    layers.Dense(
        32,
        activation="relu"
    ),

    layers.Dropout(0.3),

    layers.Dense(
        4,
        activation="softmax"
    )

])


    
# 8. 모델 컴파일
    

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()


    
# 9. 학습 설정
    

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=10,

    restore_best_weights=True,

    verbose=1

)

reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=4,

    min_lr=0.00001,

    verbose=1

)

checkpoint = ModelCheckpoint(

    MODEL_FILE,

    monitor="val_loss",

    save_best_only=True,

    verbose=1

)


    
# 10. 모델 학습
    

print("\n===== v5 학습 시작 =====")

history = model.fit(

    X_train,

    y_train,

    epochs=80,

    batch_size=16,

    validation_data=(X_val, y_val),

    class_weight=class_weights,

    callbacks=[
        early_stop,
        reduce_lr,
        checkpoint
    ],

    shuffle=True

)


    
# 11. 최적 모델 불러오기
    

model = tf.keras.models.load_model(
    MODEL_FILE
)


    
# 12. 테스트
    

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n===== 최종 테스트 결과 =====")

print("손실값:", round(float(test_loss), 4))

print(
    "전체 정확도:",
    round(float(test_accuracy) * 100, 2),
    "%"
)


    
# 13. 혼동 행렬
    

predictions = model.predict(
    X_test,
    verbose=0
)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

confusion = np.zeros((4, 4), dtype=int)

np.add.at(
    confusion,
    (y_test, predicted_labels),
    1
)

print("\n===== 혼동 행렬 =====")

print("행: 실제 동작 / 열: 예측 동작")

print(confusion)


    
# 14. 동작별 정확도
    

print("\n===== 동작별 정확도 =====")

for label in range(4):

    total_count = np.sum(y_test == label)

    correct = confusion[label, label]

    accuracy = (
        correct / total_count * 100
        if total_count > 0 else 0
    )

    print(
        f"{gesture_names[label]}: "
        f"{correct}/{total_count} "
        f"({accuracy:.2f}%)"
    )


    
# 15. 모델 저장
    

model.save(MODEL_FILE)

print("\n===== v5 학습 완료 =====")

print("저장 파일:", MODEL_FILE)

print("입력 형태:", model.input_shape)

print("출력 형태:", model.output_shape)