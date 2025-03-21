from preprocess import preprocess_frame
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import cv2
import numpy as np

# Initialize the ResNet50 model with global average pooling
feature_extractor = ResNet50(weights='imagenet', include_top=False, pooling='avg')

def extract_feature(frame):
    """
    Preprocess a frame and extract features using ResNet50.
    """
    processed_frame = preprocess_frame(frame)
    # Convert BGR to RGB for ResNet50
    img_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
    # Resize to 224x224
    img_rgb = cv2.resize(img_rgb, (224, 224))
    # Prepare the image for feature extraction
    img_batch = np.expand_dims(img_rgb.astype("float32"), axis=0)
    img_preprocessed = preprocess_input(img_batch)
    # Extract features
    features = feature_extractor.predict(img_preprocessed, verbose=0).squeeze()
    return features

def extract_features_from_video(video_path, target_fps=1):
    """
    Extract features from each frame of the given video file at a specified target fps.
    
    Parameters:
      video_path (str): Path to the video file.
      target_fps (float): Desired number of frames to process per second.
      
    Returns:
      List of feature vectors extracted from the selected frames.
    """
    cap = cv2.VideoCapture(video_path)
    features_list = []
    frame_count = 0

    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return features_list

    # Retrieve the actual fps of the video.
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 25  # Fallback value if unable to read fps

    # Calculate how many frames to skip to achieve target_fps.
    # For instance, if video_fps is 30 and target_fps is 1, then we process every 30th frame.
    frame_interval = max(1, int(round(video_fps / target_fps)))
    print(f"Video FPS: {video_fps}, extracting every {frame_interval} frame(s) for target fps: {target_fps}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            # Preprocess and extract feature from the frame.
            feat = extract_feature(frame)
            features_list.append(feat)
        frame_count += 1

    cap.release()
    return features_list