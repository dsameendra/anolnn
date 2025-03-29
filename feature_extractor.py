from preprocess import preprocess_frame
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import cv2
import numpy as np

# Initialize the ResNet50 model with global average pooling
feature_extractor = ResNet50(weights='imagenet', include_top=False, pooling='avg')

def extract_frames_from_video(video_path, target_fps=1, frame_size=(224, 224), convert_to_rgb=True):
    """
    Extract frames from a video at a specified target FPS.

    Parameters:
        video_path (str): Path to the video file.
        target_fps (float): Desired number of frames to extract per second.
        frame_size (tuple): Target size for frames (width, height). If None, no resizing is done.
        convert_to_rgb (bool): Whether to convert frames from BGR to RGB.

    Returns:
        List of frames extracted from the video.
    """
    cap = cv2.VideoCapture(video_path)
    frames_list = []
    frame_count = 0

    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return frames_list

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 25  # Fallback

    frame_interval = max(1, int(round(video_fps / target_fps)))
    print(f"Video FPS: {video_fps}, extracting every {frame_interval} frame(s) for target FPS: {target_fps}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            # Process frame if needed
            if convert_to_rgb:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            if frame_size is not None:
                frame = cv2.resize(frame, frame_size)
                
            frames_list.append(frame)
        frame_count += 1

    cap.release()
    return frames_list

def extract_feature(frame, apply_preprocessing=True, resize=True):
    """
    Preprocess a frame and extract features using ResNet50.
    Following the preprocessing pipeline:
    1. Optional highlight suppression, gamma correction, CLAHE
    2. RGB conversion (if needed)
    3. Resizing to 224x224 (if needed)
    4. Feature extraction using ResNet50
    
    Parameters:
        frame (np.array): Input frame (BGR or RGB)
        apply_preprocessing (bool): Whether to apply preprocessing steps
        resize (bool): Whether to resize the frame to 224x224
        
    Returns:
        features (np.array): Extracted feature vector
    """
    # Apply custom preprocessing if requested
    if apply_preprocessing:
        processed_frame = preprocess_frame(frame)
    else:
        processed_frame = frame
    
    # If input is BGR, convert to RGB for ResNet50
    if not is_rgb(processed_frame):
        img = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
    else:
        img = processed_frame
    
    # Resize to 224x224 if needed
    if resize and (img.shape[0] != 224 or img.shape[1] != 224):
        img = cv2.resize(img, (224, 224))
    
    # Prepare the image for feature extraction
    img_batch = np.expand_dims(img.astype("float32"), axis=0)
    img_preprocessed = preprocess_input(img_batch)
    
    # Extract features
    features = feature_extractor.predict(img_preprocessed, verbose=0).squeeze()
    return features

def is_rgb(image):
    """
    Helper function to check if an image is likely in RGB format.
    This is a heuristic since we can't directly determine color format.
    
    Parameters:
        image (np.array): Image array
        
    Returns:
        bool: True if likely RGB, False if likely BGR
    """
    # We'll assume that if the image has been read from OpenCV,
    # it's in BGR format, otherwise it's in RGB format.
    # This is a placeholder - in a real system you might need
    # metadata to definitively determine this.
    return hasattr(image, '_is_rgb') and image._is_rgb

def extract_features_from_frames(frames, apply_preprocessing=True):
    """
    Extract features from a list of frames.
    
    Parameters:
        frames (list): List of input frames
        apply_preprocessing (bool): Whether to apply preprocessing steps
        
    Returns:
        features_list (list): List of feature vectors
    """
    features_list = []
    
    for frame in frames:
        features = extract_feature(frame, apply_preprocessing)
        features_list.append(features)
        
    return features_list

def extract_features_from_video(video_path, target_fps=1, apply_preprocessing=True):
    """
    Extract features from frames of a given video at a specified target FPS.

    Parameters:
        video_path (str): Path to the video file.
        target_fps (float): Desired number of frames to process per second.
        apply_preprocessing (bool): Whether to apply preprocessing steps.

    Returns:
        List of feature vectors extracted from the frames.
    """
    # Extract frames in BGR format (no conversion, no resizing)
    frames = extract_frames_from_video(video_path, target_fps, frame_size=None, convert_to_rgb=False)
    
    # Extract features with preprocessing
    features_list = extract_features_from_frames(frames, apply_preprocessing)
    
    return features_list