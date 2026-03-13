import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import InputLayer

# Save the original from_config method
original_from_config = InputLayer.from_config

# Patch InputLayer to ignore 'batch_shape' and 'optional'
def patched_from_config(cls, config, **kwargs):
    config.pop('batch_shape', None)
    config.pop('optional', None)
    return original_from_config(cls, config)

# Apply the patch
InputLayer.from_config = classmethod(patched_from_config)

# Now load your model safely
model = load_model("hand_gesture_model.h5", compile=False)

# Wrap model with input layer if needed
# Uncomment the next line if you get input shape mismatch errors
# model = Model(inputs=input_layer, outputs=model(input_layer))

print("Model loaded successfully!")
classes = ['Palm','L','Fist','Fist_moved','Thumb',
           'Index','OK','Palm_moved','C','Down']

st.title("✋ Gesture Password Authentication")

mode = st.radio("Select Mode", ["Create Password", "Login"])

if "password" not in st.session_state:
    st.session_state.password = []

FRAME_WINDOW = st.image([])

start = st.button("Open Camera")

if start:

    cap = cv2.VideoCapture(0)

    capture = st.button("Capture Gesture")

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            st.error("Camera not working")
            break

        frame = cv2.flip(frame,1)

        img = cv2.resize(frame,(128,128))
        img = img/255.0
        img = np.expand_dims(img,axis=0)

        prediction = model.predict(img)
        gesture = classes[np.argmax(prediction)]

        cv2.putText(frame, gesture, (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,255,0),2)

        FRAME_WINDOW.image(frame, channels="BGR")

        if capture:

            if mode == "Create Password":
                st.session_state.password.append(gesture)
                st.success(f"Captured: {gesture}")

            else:
                if gesture in st.session_state.password:
                    st.success("Access Granted ✅")
                else:
                    st.error("Wrong Password ❌")

    cap.release()

st.write("Saved Password:", st.session_state.password)