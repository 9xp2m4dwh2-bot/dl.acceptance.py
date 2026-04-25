import numpy as np
import tensorflow as tf
from tensorflow import keras

# 1. 데이터
X = np.array([
    [7, 80], [3, 50], [8, 90], [2, 70], [6, 55],
    [10, 95], [1, 30], [9, 75], [4, 85], [7, 65]
])
y = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 1])

# 2. 모델 (sigmoid!)
model = keras.Sequential([
    keras.layers.Dense(1, activation='sigmoid', input_shape=[2])
])

# 3. 컴파일 (binary_crossentropy + accuracy)
model.compile(optimizer='adam', 
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 4. 학습
model.fit(X, y, epochs=500)

# 5. 예측 (새 학생!)
print(model.predict(np.array([[8, 85]])))   # 공부 8시간, 85점 → ?
