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
    # Open the video file
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        st.error("Error: Could not open video file")
        return False
        
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Ensure valid fps
    if fps <= 0:
        fps = 30  # Default to 30 fps if invalid
    
    # Create a VideoWriter object that matches the original video's FPS
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use MP4V codec for better compatibility
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Configure frame processing
    frame_idx = 0
    sequence_length = 10  # Matches the length used in feature extraction
    overlap = 9  # Matches the overlap used in feature extraction
    num_sequences = len(predictions)
    
    # Get the maximum score for consistent anomaly detection decision
    max_score = max(predictions)
    is_video_anomalous = max_score > threshold
    
    # Calculate frames per sequence in the original video
    if frame_count > 0 and num_sequences > 0:
        # This is how many original frames each prediction covers
        sequence_frames = (frame_count - 1) // num_sequences + 1
    else:
        sequence_frames = 1

    # Process each frame
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Calculate which sequence index this frame belongs to
        # Ensure the sequence index does not exceed available predictions
        sequence_index = min(frame_idx // sequence_frames, num_sequences - 1)
        
        # Get the anomaly score for this frame
        anomaly_score = predictions[sequence_index]
        is_anomaly = anomaly_score > threshold
        
        # Create a small semi-transparent overlay for text background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 45), (0, 0, 0), -1)
        alpha = 0.6  # Transparency factor
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
        
        # Always display the current anomaly score
        score_text = f"Score: {anomaly_score:.4f}"
        
        if is_video_anomalous:
            # Add "Anomaly Detected" text in red with score
            cv2.putText(
                frame, 
                "Anomaly Detected", 
                (20, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6,  # Smaller font
                (0, 0, 255),  # Red color
                1,  # Thinner line
                cv2.LINE_AA
            )
            
            # Add score on the right side
            cv2.putText(
                frame, 
                score_text, 
                (200, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6,
                (255, 255, 255),  # White color
                1,
                cv2.LINE_AA
            )
        else:
            # Add "Normal" text in green with score
            cv2.putText(
                frame, 
                "Normal", 
                (20, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6,  # Same font size
                (0, 255, 0),  # Green color
                1,  # Same line thickness
                cv2.LINE_AA
            )
            
            # Add score on the right side
            cv2.putText(
                frame, 
                score_text, 
                (150, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6,
                (255, 255, 255),  # White color
                1,
                cv2.LINE_AA
            )
        
        # Write the frame to the output video
        out.write(frame)
        frame_idx += 1

    # Release resources
    cap.release()
    out.release()
    
    # Try to convert the video to a format streamlit can display using multiple methods
    try:
        # First try using ffmpeg (external command)
        import shutil
        if shutil.which("ffmpeg"):
            # Create a temporary file for the final video
            final_output = output_path.replace('.mp4', '_final.mp4')
            # Keep the original FPS to maintain proper playback speed
            os.system(f"ffmpeg -i {output_path} -vcodec libx264 -r {fps} -pix_fmt yuv420p -f mp4 {final_output} -y")
            
            # If successful, replace the original file
            if os.path.exists(final_output) and os.path.getsize(final_output) > 0:
                os.replace(final_output, output_path)
        else:
            # If ffmpeg is not available, try using imageio
            try:
                import imageio
                frames = []
                cap = cv2.VideoCapture(output_path)
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cap.release()
                
                # Use the original FPS for the output video
                imageio.mimsave(output_path.replace('.mp4', '_imageio.mp4'), frames, fps=fps)
                if os.path.exists(output_path.replace('.mp4', '_imageio.mp4')):
                    os.replace(output_path.replace('.mp4', '_imageio.mp4'), output_path)
            except Exception as e:
                st.warning(f"Imageio conversion failed: {str(e)}")
                
                # Last resort: try with OpenCV VideoWriter with a different codec
                try:
                    cap = cv2.VideoCapture(output_path)
                    fourcc_alt = cv2.VideoWriter_fourcc(*'H264')
                    out_alt = cv2.VideoWriter(
                        output_path.replace('.mp4', '_alt.mp4'), 
                        fourcc_alt, fps, (width, height)
                    )
                    
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        out_alt.write(frame)
                    
                    cap.release()
                    out_alt.release()
                    
                    if os.path.exists(output_path.replace('.mp4', '_alt.mp4')):
                        os.replace(output_path.replace('.mp4', '_alt.mp4'), output_path)
                except Exception as e:
                    st.warning(f"Alternative codec conversion failed: {str(e)}")
    except Exception as e:
        st.warning(f"Video conversion warning: {str(e)}")
    
    # Verify the file exists and is not empty
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return True
    else:
        st.error("Failed to create valid output video")
        return False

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
    
    # Output path - use the input video name for consistency
    gradcam_video_path = os.path.join("temp", "gradcam_video.mp4")
    
    # Generate GradCAM visualization with detailed progress steps
    from gradcam import process_video_with_gradcam
    
    # Create a progress placeholder
    progress_placeholder = st.empty()
    
    # Step 1: Initial setup
    progress_placeholder.info("Step 1/3: Extracting frames for visualization")
    
    # Step 2: Processing gradcam
    def progress_callback(stage, progress):
        if stage == "extract":
            progress_placeholder.info(f"Step 1/3: Extracting frames ({progress:.0f}% complete)")
        elif stage == "process":
            progress_placeholder.info(f"Step 2/3: Generating heatmaps ({progress:.0f}% complete)")
        elif stage == "render":
            progress_placeholder.info(f"Step 3/3: Rendering explanation video ({progress:.0f}% complete)")
    
    # Process the video with gradcam
    try:
        process_video_with_gradcam(
            video_path, 
            gradcam_video_path, 
            feature_extractor, 
            prediction_model=prediction_model,
            window_size=window_size, 
            target_fps=target_fps,
            progress_callback=progress_callback  # Pass the callback if supported
        )
        
        # If no error, mark success
        progress_placeholder.success("Visual explanation generated successfully!")
    except Exception as e:
        progress_placeholder.error(f"Error generating explanation: {str(e)}")
        # Continue without failing
    
    # Clear the progress placeholder after a delay
    import time
    time.sleep(1)  # Give user time to see the success message
    progress_placeholder.empty()
    
    # Verify the output file exists and has content
    if not os.path.exists(gradcam_video_path) or os.path.getsize(gradcam_video_path) == 0:
        st.error("Failed to generate GradCAM visualization.")
        return None
        
    # Ensure video compatibility with Streamlit players    
    try:
        import shutil
        if shutil.which("ffmpeg"):
            # Create a file with consistent FPS for better playback
            final_path = os.path.join("temp", "gradcam_final.mp4")
            # Explicitly set the FPS to match the target_fps used for extraction
            os.system(f"ffmpeg -i {gradcam_video_path} -vcodec libx264 -r {target_fps} -pix_fmt yuv420p -f mp4 {final_path} -y")
            
            # If successful, use this as the final output
            if os.path.exists(final_path) and os.path.getsize(final_path) > 0:
                os.replace(final_path, gradcam_video_path)
    except Exception as e:
        st.warning(f"Warning: Final video conversion failed: {str(e)}")
    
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
    progress_placeholder = st.empty()
    progress_placeholder.info("Step 1/3: Extracting visual features from video frames")
    features = extract_features_from_video(video_path, target_fps, apply_preprocessing=True)
    
    if len(features) < window_size:
        progress_placeholder.empty()
        return {
            "success": False,
            "message": "Not enough frames to form a sequence. The video may be too short for analysis."
        }
    
    # Create overlapping sequences
    progress_placeholder.info("Step 2/3: Creating sequence windows and analyzing patterns")
    sequences = generate_overlapping_sequences(features, window_size, stride=1)
    sequences_array = np.array(sequences)
    
    # Predict anomalies
    predictions = prediction_model.predict(sequences_array).flatten()
    
    # Check if any sequence exceeds the threshold
    any_anomaly = any(pred > threshold for pred in predictions)
    max_score = max(predictions)
    max_index = list(predictions).index(max_score)
    
    # For backward compatibility, still compute aggregated score
    aggregated_score = np.mean(predictions)
    result_label = "Anomaly" if any_anomaly else "Normal"
    
    # Generate labeled video
    progress_placeholder.info("Step 3/3: Generating annotated video with detection results")
    
    # Pass target_fps to annotate_video function by adding it to a dictionary
    annotation_params = {
        'predictions': predictions,
        'threshold': threshold,
        'target_fps': target_fps,
        'window_size': window_size
    }
    annotation_success = annotate_video(video_path, labeled_video_path, predictions, threshold)
    
    # Clear progress placeholder
    progress_placeholder.empty()
    
    if not annotation_success:
        return {
            "success": False,
            "message": "Failed to annotate the video. Please check if the video format is supported."
        }
    
    # Verify the labeled video exists
    if not os.path.exists(labeled_video_path) or os.path.getsize(labeled_video_path) == 0:
        return {
            "success": False,
            "message": "Generated video is empty or not found. Please try a different video format."
        }
    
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
        "max_score": max_score,
        "max_index": max_index,
        "any_anomaly": any_anomaly,
        "labeled_video_path": labeled_video_path,
        "gradcam_video_path": gradcam_video_path,
        "original_video_path": video_path,  # Add original video path for later use
        "features": features,  # Save extracted features for reuse
        "window_size": window_size,
        "target_fps": target_fps
    } 