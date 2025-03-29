from feature_extractor import extract_features_from_video
from overlapping_sequencing import generate_overlapping_sequences
import streamlit as st
import cv2
import numpy as np
import tempfile
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import plotly.express as px
from tensorflow.keras.models import load_model
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from ncps.keras import LTC
from ncps.wirings import AutoNCP
from tensorflow.keras import backend as K
import json

# Load model configurations
with open("model_configs.json", "r") as f:
    model_configs = json.load(f)

# Get model selection options
model_names = list(model_configs.keys())


st.title("AnoLNN")
st.write("Generalisable and Explainable Video Anomaly Detection with Liquid Time-Constant Networks")

selected_model_name = st.selectbox("Select a model for anomaly detection:", model_names)
model_info = model_configs[selected_model_name]

model_path = model_info["path"]
threshold = model_info["threshold"]
class_weights = model_info["class_weights"]

@st.cache_resource
def get_feature_extractor():
    # Initialize the ResNet50 model with global average pooling for feature extraction
    return ResNet50(weights='imagenet', include_top=False, pooling='avg')

feature_extractor = get_feature_extractor()

def focal_loss_with_class_weight(class_weights, gamma=2.0):
    def loss(y_true, y_pred):
        epsilon = K.epsilon()  # Small constant to avoid log(0)
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)  # Clip predictions
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)  # Compute p_t
        weight = y_true * class_weights[1] + (1 - y_true) * class_weights[0]
        focal_weight = weight * K.pow(1 - pt, gamma)  # Combine with focal term
        return K.mean(-focal_weight * K.log(pt))  # Compute loss
    return loss

# Update loss function with selected model's class weights
loss_fn = focal_loss_with_class_weight(class_weights, gamma=2.0)

model = load_model(model_path, custom_objects={'loss': loss_fn})

st.write("Upload a video file to process it and predict anomaly scores.")

uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save the uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    # Display uploaded video
    st.video(video_path)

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
            
            # Use a threshold to determine if an anomaly is detected
            if aggregated_score > threshold:
                result_label = "Anomaly Detected"
            else:
                result_label = "Normal"
            st.write(f"**Prediction:** {result_label}")
            
            # Plot anomaly score for each sequence using Plotly with y-axis scale from 0 to 1
            fig = px.line(
                x=list(range(len(predictions))), 
                y=predictions, 
                markers=True, 
                labels={"x": "Sequence Index", "y": "Anomaly Score"},
                title="Anomaly Scores per Sequence"
            )
            fig.update_yaxes(range=[0, 1])  # Set y-axis scale from 0 to 1

            # Add a dashed line for the threshold
            fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Threshold", annotation_position="top right")

            st.plotly_chart(fig)