import cv2
import imageio
import numpy as np
import os
from feature_extractor import extract_features_from_video, extract_frames_from_video
from overlapping_sequencing import generate_overlapping_sequences
import streamlit as st

def annotate_video(input_path, output_path, predictions, threshold):
    """
    Annotate a video with anomaly detection results.
    
    Args:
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

def generate_explanation(video_path, feature_extractor, prediction_model, window_size=10, target_fps=1):
    """
    Generate GradCAM visualization for a video.
    
    Args:
        video_path (str): Path to the input video
        feature_extractor: Feature extraction model
        prediction_model: Loaded prediction model
        window_size (int): Size of the sequence window
        target_fps (int): Target frames per second to extract
        
    Returns:
        str: Path to the generated GradCAM video
    """
    # Create temp directory if it doesn't exist
    os.makedirs("temp", exist_ok=True)
    
    # Output path
    gradcam_video_path = os.path.join("temp", "gradcam_video.mp4")
    
    # Generate GradCAM visualization
    from gradcam import process_video_with_gradcam
    st.info("Generating GradCAM explanation...")
    process_video_with_gradcam(
        video_path, 
        gradcam_video_path, 
        feature_extractor, 
        prediction_model=prediction_model,
        window_size=window_size, 
        target_fps=target_fps
    )
    
    return gradcam_video_path

def process_video_analysis(video_path, prediction_model, feature_extractor, threshold, 
                          window_size=10, target_fps=1, use_gradcam=False):
    """
    Process video for anomaly detection and visualization.
    
    Args:
        video_path (str): Path to the input video
        prediction_model: Loaded prediction model
        feature_extractor: Feature extraction model
        threshold (float): Anomaly detection threshold
        window_size (int): Size of the sequence window
        target_fps (int): Target frames per second to extract
        use_gradcam (bool): Whether to generate GradCAM visualization
        
    Returns:
        dict: Dictionary containing analysis results and paths to generated videos
    """
    # Create temp directory if it doesn't exist
    os.makedirs("temp", exist_ok=True)
    
    # Output paths
    labeled_video_path = os.path.join("temp", "labeled_video.mp4")
    gradcam_video_path = None
    
    # Extract features
    st.info("Extracting features from the video...")
    features = extract_features_from_video(video_path, target_fps, apply_preprocessing=True)
    
    if len(features) < window_size:
        return {
            "success": False,
            "message": "Not enough frames to form a sequence"
        }
    
    # Create overlapping sequences
    sequences = generate_overlapping_sequences(features, window_size, stride=1)
    sequences_array = np.array(sequences)
    
    # Predict anomalies
    st.info("Predicting anomaly scores...")
    predictions = prediction_model.predict(sequences_array).flatten()
    aggregated_score = np.mean(predictions)
    result_label = "Anomaly" if aggregated_score > threshold else "Normal"
    
    # Generate labeled video
    st.info("Generating labeled video...")
    annotate_video(video_path, labeled_video_path, predictions, threshold)
    
    # Generate GradCAM video if requested
    if use_gradcam:
        gradcam_video_path = generate_explanation(
            video_path, 
            feature_extractor, 
            prediction_model, 
            window_size, 
            target_fps
        )
    
    # Return results
    return {
        "success": True,
        "predictions": predictions,
        "aggregated_score": aggregated_score,
        "result_label": result_label,
        "labeled_video_path": labeled_video_path,
        "gradcam_video_path": gradcam_video_path,
        "original_video_path": video_path,  # Add original video path for later use
        "features": features,  # Save extracted features for reuse
        "window_size": window_size,
        "target_fps": target_fps
    } 