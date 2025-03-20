import os
import numpy as np
import preprocess
import feature_extractor
import overlapping_sequencing

def process_video(video_path, sequence_length, overlap, save_dir):
    """
    Process a video file by extracting frame features, generating overlapping sequences,
    and saving each sequence as a .npy file.
    
    Parameters:
    - video_path: Path to the input video file.
    - sequence_length: Number of frames per sequence.
    - overlap: Number of overlapping frames between consecutive sequences.
    - save_dir: Directory to save the output .npy sequence files.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Extract features from the video
    features = feature_extractor.extract_features_from_video(video_path)
    if len(features) < sequence_length:
        print("Not enough frames to form a sequence.")
        return
    
    # Generate overlapping sequences
    sequences = overlapping_sequencing.generate_overlapping_sequences(features, sequence_length, overlap)
    
    # Save each sequence as a .npy file
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    for idx, seq in enumerate(sequences):
        sequence_file = f"{video_name}_seq_{idx}.npy"
        save_path = os.path.join(save_dir, sequence_file)
        np.save(save_path, seq)
        print(f"Saved sequence {idx} to {save_path}")
    
    print("Video processing complete.")