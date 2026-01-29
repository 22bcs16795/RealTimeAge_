import streamlit as st
import cv2
import numpy as np
from PIL import Image
from deepface import DeepFace

st.set_page_config(page_title="Real-Time Age Detection", page_icon="🎭")
st.title("🎭 Real-Time Age Detection")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

age_history = []

camera_input = st.camera_input("Take a photo")

if camera_input is not None:
    img = np.array(Image.open(camera_input))
    frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        try:
            face_img = frame[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (224, 224))
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

            result = DeepFace.analyze(face_img, actions=['age'], enforce_detection=False)
            age = int(result[0]['age'])

            age_history.append(age)
            if len(age_history) > 5:
                age_history.pop(0)

            age_avg = sum(age_history) // len(age_history)

            cv2.putText(frame, f"Age: {age_avg}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        except Exception as e:
            st.write("Error:", e)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    st.i

