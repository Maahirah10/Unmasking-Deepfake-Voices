
import streamlit as st
import numpy as np
import librosa
import librosa.display
import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img
import tensorflow as tf
import lime
from lime import lime_image
from skimage.segmentation import mark_boundaries
import cv2

st.set_page_config(page_title="Deepfake Audio Detection", page_icon="")

class_names = ['fake', 'real']  # Corrected order

def save_file(sound_file):
    os.makedirs('audio_files', exist_ok=True)
    file_path = os.path.join('audio_files', sound_file.name)
    with open(file_path, 'wb') as f:
        f.write(sound_file.getbuffer())

def create_spectrogram(sound):
    audio_file = os.path.join('audio_files', sound)
    fig = plt.figure()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    y, sr = librosa.load(audio_file)
    ms = librosa.feature.melspectrogram(y=y, sr=sr)
    log_ms = librosa.power_to_db(ms, ref=np.max)
    librosa.display.specshow(log_ms, sr=sr)
    plt.savefig('melspectrogram.png')
    image_data = load_img('melspectrogram.png', target_size=(224, 224))
    st.image(image_data, caption="Spectrogram")
    return image_data

def predictions(image_data, model):
    img_array = np.array(image_data) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_batch)
    class_label = np.argmax(prediction)
    print("Prediction raw output:", prediction)
    print("Predicted class index:", class_label)
    return class_label, prediction
    st.write("Class probabilities:", prediction[0])


def lime_predict(image_data, model):
    img_array = np.array(image_data) / 255.0
    explainer = lime.lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        img_array.astype('float64'),
        model.predict,
        hide_color=0,
        num_samples=1000
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    temp, mask = explanation.get_image_and_mask(
        np.argmax(model.predict(np.expand_dims(img_array, axis=0))[0]),
        positive_only=False,
        num_features=8,
        hide_rest=True
    )
    axs[0].imshow(image_data)
    axs[0].set_title("Original")
    axs[1].imshow(mark_boundaries(temp, mask))
    axs[1].set_title("LIME Explanation")
    st.pyplot(fig)

def homepage():
    st.write("___")
    st.subheader("Choose a .wav file")
    uploaded_file = st.file_uploader("", type='wav')
    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        save_file(uploaded_file)
        st.write("### Generating Spectrogram...")
        spec = create_spectrogram(uploaded_file.name)
        model = tf.keras.models.load_model("saved models/model.h5")
        st.write("### Predicting...")
        class_label, prediction = predictions(spec, model)
        st.success(f"The uploaded audio is **{class_names[class_label]}**.")
        if st.button("Show XAI Metrics"):
            st.write("### LIME Explanation")
            lime_predict(spec, model)
    else:
        st.info("Please upload a .wav file")

def about():
    st.title("About this project")
    st.markdown("""
    This project detects deepfake audio using a CNN model trained on MEL spectrograms.
    It includes XAI methods like **LIME** to show which parts of the spectrogram contributed to the prediction.
    """)

def main():
    page = st.sidebar.selectbox("Navigate", ["Homepage", "About"])
    if page == "Homepage":
        st.title("Deepfake Audio Detection using XAI")
        homepage()
    elif page == "About":
        about()

if __name__ == "__main__":
    main()
