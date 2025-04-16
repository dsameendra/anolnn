import cv2
import imageio
import numpy as np
import os
from feature_extractor import extract_features_from_video, extract_frames_from_video
from overlapping_sequencing import generate_overlapping_sequences
import streamlit as st
import time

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
    if not cap.isOpened():
        st.error("Error: Could not open video file")
        return False
        

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Ensure valid fps
    if fps <= 0:
        fps = 30  # Default to 30 fps if invalid
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use MP4V codec for better compatibility
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_idx = 0

    max_score = max(predictions)
    is_video_anomalous = max_score > threshold
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Create a small semi-transparent overlay for text background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 45), (0, 0, 0), -1)
        alpha = 0.6  # Transparency factor
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

        if is_video_anomalous:
            # Add "Anomaly Detected" text in red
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

        else:
            # Add "Normal" text in green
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
            
        out.write(frame)
        frame_idx += 1

    # Release resources
    cap.release()
    out.release()
    
    # convert the video to a format streamlit can display
    try:
        # use ffmpeg to convert the video to a compatible format
        import shutil
        if shutil.which("ffmpeg"):
            final_output = output_path.replace('.mp4', '_final.mp4')
            os.system(f"ffmpeg -i {output_path} -vcodec libx264 -r {fps} -pix_fmt yuv420p -f mp4 {final_output} -y")
            
            # If successful, replace the original file
            if os.path.exists(final_output) and os.path.getsize(final_output) > 0:
                os.replace(final_output, output_path)
        else:
            # If ffmpeg is unable to do it, try using imageio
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
                
                imageio.mimsave(output_path.replace('.mp4', '_imageio.mp4'), frames, fps=fps)
                if os.path.exists(output_path.replace('.mp4', '_imageio.mp4')):
                    os.replace(output_path.replace('.mp4', '_imageio.mp4'), output_path)
            except Exception as e:
                st.warning(f"Imageio conversion failed: {str(e)}")
                
                # else try using cv2 with an alternative codec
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

    # the temp directory
    os.makedirs("temp", exist_ok=True)
    
    gradcam_video_path = os.path.join("temp", "gradcam_video.mp4")
    
    from gradcam import process_video_with_gradcam
    
    progress_placeholder = st.empty()
    
    progress_placeholder.info("Step 1/3: Extracting frames for visualization")

    def progress_callback(stage, progress):
        if stage == "extract":
            progress_placeholder.info(f"Step 1/3: Extracting frames ({progress:.0f}% complete)")
        elif stage == "process":
            progress_placeholder.info(f"Step 2/3: Generating heatmaps ({progress:.0f}% complete)")
        elif stage == "render":
            progress_placeholder.info(f"Step 3/3: Rendering explanation video ({progress:.0f}% complete)")
    
    try:
        process_video_with_gradcam(
            video_path, 
            gradcam_video_path, 
            feature_extractor, 
            prediction_model=prediction_model,
            window_size=window_size, 
            target_fps=target_fps,
            progress_callback=progress_callback # give callback function to update progress
        )
        
        progress_placeholder.success("Visual explanation generated successfully!") # mark as success
    except Exception as e:
        # show errorr and ontinue to function without failing
        progress_placeholder.error(f"Error generating explanation: {str(e)}")
    
    time.sleep(1)  # small delay to let user  see the success message
    progress_placeholder.empty()
    
    # verify the output file exists and has content
    if not os.path.exists(gradcam_video_path) or os.path.getsize(gradcam_video_path) == 0:
        st.error("Failed to generate GradCAM visualization.")
        return None
        
    try:
        import shutil
        if shutil.which("ffmpeg"):
            final_path = os.path.join("temp", "gradcam_final.mp4")
            os.system(f"ffmpeg -i {gradcam_video_path} -vcodec libx264 -r {target_fps} -pix_fmt yuv420p -f mp4 {final_path} -y")
            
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
    # temp directory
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
    
    # create overlapping sequences
    progress_placeholder.info("Step 2/3: Creating sequence windows and analyzing patterns")
    sequences = generate_overlapping_sequences(features, window_size, stride=1)
    sequences_array = np.array(sequences)
    
    # predict anomalies
    predictions = prediction_model.predict(sequences_array).flatten()
    
    # check if any sequence exceeds the threshold
    any_anomaly = any(pred > threshold for pred in predictions)
    max_score = max(predictions)
    max_index = list(predictions).index(max_score)
    
    aggregated_score = np.mean(predictions)
    result_label = "Anomaly" if any_anomaly else "Normal"
    
    # generate labeled video
    progress_placeholder.info("Step 3/3: Generating annotated video with detection results")
    
    annotation_params = {
        'predictions': predictions,
        'threshold': threshold,
        'target_fps': target_fps,
        'window_size': window_size
    }
    annotation_success = annotate_video(video_path, labeled_video_path, predictions, threshold)
    
    # clear progress placeholder
    progress_placeholder.empty()
    
    if not annotation_success:
        return {
            "success": False,
            "message": "Failed to annotate the video. Please check if the video format is supported."
        }
    
    # see if labeled video exists
    if not os.path.exists(labeled_video_path) or os.path.getsize(labeled_video_path) == 0:
        return {
            "success": False,
            "message": "Generated video is empty or not found. Please try a different video format."
        }
    
    # generate GradCAM video if requested
    if use_gradcam:
        gradcam_video_path = generate_explanation(
            video_path, 
            feature_extractor, 
            prediction_model, 
            window_size, 
            target_fps
        )
    
    # return results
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