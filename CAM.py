import cv2
import numpy as np
from keras.models import load_model
from PIL import Image, ImageOps

model = load_model("converted_keras/keras_model.h5", compile=False)
class_names = open("converted_keras/labels.txt", "r").readlines()

# 🔥 ESP32-CAM stream
cap = cv2.VideoCapture("http://192.168.4.1")
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        continue

    image = Image.fromarray(frame).convert("RGB")
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array

    prediction = model.predict(data)
    index = np.argmax(prediction)
    class_name = class_names[index][2:].strip()
    confidence = prediction[0][index]

    # 🔥 Show detection
    cv2.putText(frame, f"{class_name} {confidence:.2f}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Monkey Detection (ESP32)", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
