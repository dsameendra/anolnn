from preprocess import preprocess_frame
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import cv2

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


def extract_features_from_video(video_path):
    """
    Extract features from each frame of the given video file.
    """
    cap = cv2.VideoCapture(video_path)
    features_list = []
    frame_count = 0

    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return features_list

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        feat = extract_feature(frame)
        features_list.append(feat)
        frame_count += 1
        print(f"Processed frame {frame_count}")

    cap.release()
    return features_list