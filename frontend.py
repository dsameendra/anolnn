from feature_extractor import extract_features_from_video
from overlapping_sequencing import generate_overlapping_sequences
import streamlit as st
import cv2
import numpy as np
import tempfile
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from ncps.keras import LTC
from ncps.wirings import AutoNCP
from tensorflow.keras import backend as K

# # @st.cache_resource
# def load_anomaly_model(model_path, custom_objects=None):
#     # Load the pre-saved anomaly detection model
#     return load_model(model_path, custom_objects=custom_objects)

@st.cache_resource
def get_feature_extractor():
    # Initialize the ResNet50 model with global average pooling for feature extraction
    return ResNet50(weights='imagenet', include_top=False, pooling='avg')

feature_extractor = get_feature_extractor()

# Define your class weights (adjust as needed)
class_weights = [0.5, 2.0] 

def focal_loss_with_class_weight(class_weights, gamma=2.0):
    def loss(y_true, y_pred):
        epsilon = K.epsilon()  # Small constant to avoid log(0)
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)  # Clip predictions
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)  # Compute p_t
        weight = y_true * class_weights[1] + (1 - y_true) * class_weights[0]
        focal_weight = weight * K.pow(1 - pt, gamma)  # Combine with focal term
        return K.mean(-focal_weight * K.log(pt))  # Compute loss
    return loss

# Generate the loss function with the desired parameters
loss_fn = focal_loss_with_class_weight(class_weights, gamma=2.0)

# Load the anomaly detection model (ensure that 'anomaly_model.h5' is in your working directory)
model = load_model("models/roadaccidents-ltc-model-v3-64n-4m-32batch-3-20.keras", custom_objects={'loss': loss_fn})

st.title("Video Anomaly Detection")
st.write("Upload a video file to process it and predict anomaly scores.")

uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save the uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    if st.button("Process Video"):
        st.info("Extracting features at 1 fps from the video...")
        features = extract_features_from_video(video_path)
        
        if len(features) < 10:
            st.error("Not enough frames were extracted to form a sequence. Please try a longer video.")
        else:
            # Generate overlapping sequences (each sequence has 10 frames; here we use an overlap of 5)
            sequences = generate_overlapping_sequences(features, sequence_length=10, overlap=5)
            st.write(f"Generated {len(sequences)} sequences from the video.")
            
            # Convert the list of sequences into a numpy array of shape (num_sequences, 10, 2048)
            sequences_array = np.array(sequences)
            st.info("Predicting anomaly scores for each sequence...")
            predictions = model.predict(sequences_array)
            predictions = predictions.flatten()  # Assuming the model outputs a single score per sequence
            
            # Aggregate the anomaly scores (e.g., using the mean)
            aggregated_score = np.mean(predictions)
            st.write(f"**Aggregated Anomaly Score:** {aggregated_score:.4f}")
            
            # Use a threshold to determine if an anomaly is detected (here threshold is 0.5)
            threshold = 0.5
            if aggregated_score > threshold:
                result_label = "Anomaly Detected"
            else:
                result_label = "Normal"
            st.write(f"**Prediction:** {result_label}")
            
            # Plot anomaly score for each sequence
            fig, ax = plt.subplots()
            ax.plot(range(len(predictions)), predictions, marker='o')
            ax.set_xlabel("Sequence Index")
            ax.set_ylabel("Anomaly Score")
            ax.set_title("Anomaly Scores per Sequence")
            st.pyplot(fig)