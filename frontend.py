from feature_extractor import extract_features_from_video
from overlapping_sequencing import generate_overlapping_sequences
import streamlit as st
import cv2
import imageio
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
from gradcam import process_video_with_gradcam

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

def annotate_video(input_path, output_path, predictions, threshold):
    """
    Annotate a video with anomaly detection results.
    
    Parameters:
        input_path (str): Path to the input video.
        output_path (str): Path to save the annotated video.
        predictions (array): Array of anomaly scores for each sequence.
        threshold (float): Threshold for anomaly detection.
    """
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    writer = imageio.get_writer(output_path, fps=fps, format='FFMPEG', codec='libx264')

    frame_idx = 0
    sequence_length = 10  # Matches the length used in feature extraction
    overlap = 9  # Matches the overlap used in feature extraction
    num_sequences = len(predictions)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Ensure sequence index does not exceed available predictions
        sequence_index = frame_idx // (sequence_length - overlap)
        if sequence_index >= num_sequences:
            sequence_index = num_sequences - 1  # Use last sequence if out of bounds

        anomaly_score = predictions[sequence_index]

        # Determine label
        label = "Anomaly Detected" if anomaly_score > threshold else "Normal"
        color = (0, 0, 255) if anomaly_score > threshold else (0, 255, 0)

        # Add label overlay on the frame with smaller font size (0.7 instead of 1.0)
        cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_idx += 1

    cap.release()
    writer.close()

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
        st.info("Extracting features from the video...")
        # Extract features with the same preprocessing as in training
        features = extract_features_from_video(video_path, target_fps=1, apply_preprocessing=True)
        
        if len(features) < 10:
            st.error("Not enough frames were extracted to form a sequence. Please try a longer video.")
        else:
            # Create overlapping sequences with stride=1 (maximum overlap)
            sequences = generate_overlapping_sequences(features, sequence_length=10, stride=1)
            sequences_array = np.array(sequences)
            st.info("Predicting anomaly scores for each sequence...")
            predictions = model.predict(sequences_array).flatten()

            aggregated_score = np.mean(predictions)
            st.write(f"**Aggregated Anomaly Score:** {aggregated_score:.4f}")

            result_label = "Anomaly" if aggregated_score > threshold else "Normal"
            st.write(f"**Prediction:** {result_label}")

            # Generate labeled video
            labeled_video_path = "labeled_video.mp4"
            annotate_video(video_path, labeled_video_path, predictions, threshold)

            # Display the labeled video
            st.video(labeled_video_path)

            # Plot anomaly scores
            fig = px.line(
                x=list(range(len(predictions))), 
                y=predictions, 
                markers=True, 
                labels={"x": "Sequence Index", "y": "Anomaly Score"},
                title="Anomaly Scores per Sequence"
            )
            fig.update_yaxes(range=[0, 1])
            fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Threshold", annotation_position="top right")
            st.plotly_chart(fig)

            # GradCAM processing
            gradcam_video_path = "gradcam_video.mp4"
            st.info("Generating GradCAM explanation for the video...")
            process_video_with_gradcam(
                video_path, 
                gradcam_video_path, 
                feature_extractor, 
                prediction_model=model,
                window_size=10, 
                target_fps=1
            )

            # Display the GradCAM-explained video
            st.write("### GradCAM Visualization")
            st.video(gradcam_video_path)