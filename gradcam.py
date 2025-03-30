import cv2
import numpy as np
import tensorflow as tf
import imageio
from tensorflow.keras.applications.resnet50 import preprocess_input
import matplotlib.pyplot as plt
import streamlit as st
from feature_extractor import extract_frames_from_video, extract_features_from_frames
from overlapping_sequencing import generate_overlapping_sequences
import os

def apply_gradcam_overlay(img, heatmap, alpha=0.4):
    """
    Apply a GradCAM heatmap overlay onto an image.
    
    Args:
        img (np.array): The original image array in RGB.
        heatmap (np.array): The GradCAM heatmap.
        alpha (float): Transparency factor for the heatmap overlay.

    Returns:
        overlay_img (np.array): The resulting image with GradCAM overlay.
    """
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    
    # Convert to RGB if needed (OpenCV uses BGR)
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_rgb = img  # Assume input is already RGB
    else:
        img_rgb = img
        
    overlay_img = cv2.addWeighted(heatmap_colored, alpha, img_rgb, 1 - alpha, 0)
    return overlay_img

def compute_gradcam_heatmap(img_array, model, last_conv_layer_name="conv5_block3_out", pred_index=None):
    """
    Compute a GradCAM heatmap for a preprocessed image.

    Args:
        img_array (np.array): Preprocessed image array of shape (1, height, width, channels).
        model (tf.keras.Model): The CNN model.
        last_conv_layer_name (str): Name of the target convolutional layer.
        pred_index (int, optional): Index of the target class for which to compute gradients.
                                    If None, the class with the highest prediction is used.

    Returns:
        heatmap (np.array): The GradCAM heatmap as a numpy array normalized between 0 and 1.
    """
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val == 0:
        return heatmap.numpy()
    heatmap /= max_val
    return heatmap.numpy()

def predict_anomalies(sequences, prediction_model):
    """
    Predict anomaly probabilities for overlapping sequences by looping over each sequence.
    
    Args:
        sequences (np.array or list): Array or list of overlapping feature sequences.
        prediction_model (tf.keras.Model): Model for anomaly prediction.
        
    Returns:
        predictions (np.array): Array of anomaly scores.
    """
    predictions = []
    for seq in sequences:
        # Add batch dimension
        seq_batch = np.expand_dims(seq, axis=0)
        # Get prediction
        pred = prediction_model.predict(seq_batch, verbose=0)
        predictions.append(pred[0][0])  # Assuming output is [[score]]
    return np.array(predictions)

def process_video_with_gradcam(video_path, output_path, feature_extractor, prediction_model=None, 
                              window_size=10, target_fps=1, frame_size=(224, 224),
                              last_conv_layer_name="conv5_block3_out", alpha=0.4,
                              progress_callback=None):
    """
    Process a video with GradCAM visualization and optionally anomaly prediction.
    
    This function:
      - Loads frames from the video.
      - Extracts features and creates overlapping sequences.
      - Predicts anomaly probabilities (looping over each sequence).
      - Computes and saves GradCAM overlays for each frame.
    
    Parameters:
        video_path (str): Path to the input video.
        output_path (str): Path to save the processed video.
        feature_extractor (tf.keras.Model): Model for feature extraction.
        prediction_model (tf.keras.Model, optional): Model for anomaly prediction.
        window_size (int): Size of sequence window for anomaly prediction.
        target_fps (int): Frames per second to extract.
        frame_size (tuple): Size to resize frames to (width, height).
        last_conv_layer_name (str): Name of the last convolutional layer for GradCAM.
        alpha (float): Transparency of the GradCAM overlay.
        progress_callback (callable): Optional callback for progress updates (stage, percentage)
    """
    # 1. Extract frames
    if progress_callback:
        progress_callback("extract", 0)
    
    frames = extract_frames_from_video(video_path, target_fps, frame_size, convert_to_rgb=True)
    if not frames:
        raise ValueError("No frames extracted from video.")
    
    # Get video properties from source just for reference (not for FPS)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open source video.")
    
    # Get original duration
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Close video capture
    cap.release()
    
    if progress_callback:
        progress_callback("extract", 100)
    
    # Initialize video writer using target_fps to ensure correct playback speed
    # This ensures GradCAM video plays at the same rate frames were extracted
    writer = imageio.get_writer(output_path, fps=target_fps, format='FFMPEG', codec='libx264')
    
    # 2. If prediction model is provided, compute anomaly scores
    if progress_callback:
        progress_callback("process", 0)
    
    if prediction_model is not None:
        # Extract features with preprocessing
        features = extract_features_from_frames(frames, apply_preprocessing=True)
        
        # 3. Create sequences with stride=1 (maximum overlap)
        sequences = generate_overlapping_sequences(features, window_size, stride=1)
        
        if len(sequences) > 0:
            # Convert to numpy array if it's a list
            sequences_array = np.array(sequences)
            # 4. Predict anomalies
            anomaly_scores = predict_anomalies(sequences, prediction_model)
            
            # If we have fewer predictions than frames, pad the predictions
            if len(anomaly_scores) < len(frames):
                padding = len(frames) - len(anomaly_scores)
                anomaly_scores = np.pad(anomaly_scores, (0, padding), 'edge')
        else:
            anomaly_scores = np.zeros(len(frames))
    else:
        anomaly_scores = np.zeros(len(frames))
    
    if progress_callback:
        progress_callback("process", 100)
        progress_callback("render", 0)
    
    # 5. Process each frame with GradCAM
    total_frames = len(frames)
    for i, frame in enumerate(frames):
        # Update progress
        if progress_callback and i % max(1, total_frames // 10) == 0:  # Update every 10%
            progress_percentage = (i / total_frames) * 100
            progress_callback("render", progress_percentage)
            
        # Prepare image for GradCAM
        img_batch = np.expand_dims(frame.astype("float32"), axis=0)
        img_preprocessed = preprocess_input(img_batch)
        
        # Generate GradCAM heatmap
        heatmap = compute_gradcam_heatmap(img_preprocessed, feature_extractor, last_conv_layer_name)
        
        # Apply overlay
        overlay_img = apply_gradcam_overlay(frame, heatmap, alpha)
        
        # Add frame to video
        writer.append_data(overlay_img)
    
    # Final progress update
    if progress_callback:
        progress_callback("render", 100)
    
    writer.close()
    
    # Ensure the video is compatible with streamlit, but maintain the target_fps
    try:
        # Convert using ffmpeg if available, but preserve the frame rate
        import shutil
        if shutil.which("ffmpeg"):
            temp_output = output_path.replace('.mp4', '_temp.mp4')
            os.system(f"ffmpeg -i {output_path} -vcodec libx264 -r {target_fps} -pix_fmt yuv420p -f mp4 {temp_output} -y")
            
            if os.path.exists(temp_output) and os.path.getsize(temp_output) > 0:
                os.replace(temp_output, output_path)
    except Exception as e:
        print(f"Warning: Failed to convert explanation video: {str(e)}")
    
    return output_path