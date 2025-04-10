import streamlit as st
import tempfile
import plotly.express as px
import os
import sys
import numpy as np
import subprocess
import shutil
import cv2

# Import utility functions
from utils.model_loader import load_feature_extractor, load_prediction_model
from utils.video_utils import process_video_analysis, generate_explanation
from gradcam import generate_single_frame_gradcam, plot_gradcam_explanation
from integrated_gradients import compute_attributions, plot_attributions

def convert_to_mp4(input_file):
    """
    Convert any video file to MP4 format for better compatibility with Streamlit's video player.
    
    Args:
        input_file: Path to the input video file
        
    Returns:
        Path to the converted MP4 file or original file if conversion not needed
    """
    # If already MP4, no conversion needed
    if input_file.lower().endswith('.mp4'):
        return input_file
        
    # Check if FFmpeg is installed
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except (subprocess.SubprocessError, FileNotFoundError):
        st.warning("FFmpeg not found. Non-MP4 videos may not play correctly. Install FFmpeg for better compatibility.")
        return input_file
        
    # Convert to MP4
    output_file = input_file.rsplit('.', 1)[0] + '.mp4'
    try:
        subprocess.run(
            ["ffmpeg", "-i", input_file, "-c:v", "libx264", "-c:a", "aac", "-strict", "experimental", 
             "-b:a", "192k", "-y", output_file],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
        )
        return output_file
    except subprocess.SubprocessError:
        st.warning("Error converting video format. Using original file.")
        return input_file

def display_detection_results(results, threshold, key_suffix=""):
    """
    Display anomaly detection results in the Streamlit app.
    
    Args:
        results: Dictionary containing detection results
        threshold: Anomaly detection threshold
        key_suffix: Suffix to add to element keys for uniqueness
    """
    # Check if any sequence is anomalous based on max score
    max_score = max(results["predictions"])
    any_anomaly = max_score > threshold
    
    # Get the aggregated score (mean of all predictions)
    aggregated_score = results.get("aggregated_score", np.mean(results["predictions"]))
    
    # Display results in a card-like container
    st.subheader("Detection Results")
    
    # Show prediction status first - based on maximum score
    if any_anomaly:
        st.error(f"**Prediction: Anomaly Detected**")
    else:
        st.success(f"**Prediction: Normal**")
    
    # Show both scores in a two-column layout
    col1, col2 = st.columns(2)
    
    with col1:
        # Show maximum anomaly score
        st.metric(
            label="Maximum Anomaly Score", 
            value=f"{max_score:.4f}",
            delta=f"{max_score - threshold:.4f} from threshold",
            delta_color="inverse"
        )
    
    with col2:
        # Show aggregated anomaly score
        st.metric(
            label="Aggregated Anomaly Score (Mean)",
            value=f"{aggregated_score:.4f}",
            delta=f"{aggregated_score - threshold:.4f} from threshold",
            delta_color="inverse"
        )
    
    # Add description about anomaly score calculation
    st.caption("""
    Anomaly score represents the model's confidence that a sequence contains abnormal activity.
    Maximum score shows the highest anomaly value detected, while aggregated score shows the mean of all predictions.
    Higher scores indicate higher likelihood of anomaly.
    """)
    
    # Display the labeled video
    st.subheader("Analyzed Video")
    st.video(results["labeled_video_path"])
    
    # Plot anomaly scores below the video
    st.subheader("Anomaly Score Analysis")
    fig = px.line(
        x=list(range(len(results["predictions"]))), 
        y=results["predictions"], 
        markers=True, 
        labels={"x": "Sequence Index", "y": "Anomaly Score"},
        title="Anomaly Scores per Sequence"
    )
    fig.update_yaxes(range=[0, 1])
    fig.add_hline(y=threshold, line_dash="dash", line_color="red", 
                annotation_text="Threshold", annotation_position="top right")
    
    st.plotly_chart(fig, use_container_width=True, key=f"anomaly_plot{key_suffix}")

def anomaly_detection_page():
    st.title("AnoLNN")
    st.write("Generalisable and Explanable Video Anomaly Detection with Liquid Time-Constant Networks")
    
    # Initialize tab index in session state if not already there
    if "active_tab_index" not in st.session_state:
        st.session_state.active_tab_index = 0
    
    # Get the model configurations from session state
    model_configs = st.session_state.model_configs
    model_name = st.session_state.get("selected_model", list(model_configs.keys())[0])
    model_info = model_configs[model_name]
    threshold = model_info["threshold"]
    
    # File upload
    uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"], 
                                      key="video_uploader")
    
    # Clear previous results when a new file is uploaded
    if uploaded_file is not None and 'last_uploaded_file' in st.session_state and uploaded_file != st.session_state.last_uploaded_file:
        st.session_state.processed_results = None
        st.session_state.explanation_generated = False
        st.session_state.just_processed = False
        st.session_state.ig_explanation_generated = False  # Reset integrated gradients flag
    
    # Store current file for comparison
    if uploaded_file is not None:
        st.session_state.last_uploaded_file = uploaded_file

    if uploaded_file is not None:
        # Save the uploaded video to a temporary file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}")
        tfile.write(uploaded_file.read())
        video_path = tfile.name
        
        # Convert to MP4 if necessary for better compatibility
        playable_video_path = convert_to_mp4(video_path)

        # Display uploaded video
        st.subheader("Uploaded Video")
        st.video(playable_video_path)

        # Process Video button
        process_button = st.button("Process Video", use_container_width=True)
        
        if process_button:
            # Reset state when processing a new video
            st.session_state.explanation_generated = False
            st.session_state.just_processed = True
            st.session_state.ig_explanation_generated = False
            
            # Load models for current selection
            feature_extractor = None
            prediction_model = None
            
            # Show progress with more detailed information
            with st.spinner("Loading model..."):
                feature_extractor = load_feature_extractor()
                prediction_model = load_prediction_model(
                    model_info["path"], 
                    model_info["class_weights"]
                )
                st.info(f"Using model: {model_name} with threshold: {threshold}")
            
            # Process video with detailed progress feedback - let the function handle progress updates
            with st.spinner("Processing video..."):
                results = process_video_analysis(
                    video_path, 
                    prediction_model, 
                    feature_extractor, 
                    threshold,
                    target_fps=model_info.get("fps", 1)  # Use the configured FPS or default to 1
                )
            
            # Convert labeled video to MP4 if needed
            if results["success"] and "labeled_video_path" in results:
                results["labeled_video_path"] = convert_to_mp4(results["labeled_video_path"])
                
            # Store results in session state for later use
            st.session_state.processed_results = results
            
            if not results["success"]:
                st.error(results["message"])
            else:
                # Display results
                display_detection_results(results, threshold, "_initial")
        else:
            # Reset the just_processed flag if the button wasn't clicked
            st.session_state.just_processed = False

        # Display detection results if they exist and we didn't just process the video
        if (st.session_state.processed_results and 
            st.session_state.processed_results["success"] and 
            not st.session_state.just_processed):
            display_detection_results(st.session_state.processed_results, threshold, "_persistent")

        # Only show explanation options if video has been processed
        if st.session_state.processed_results and st.session_state.processed_results["success"]:
            # Create tabs for different explanation methods
            explanation_tabs = st.tabs(["GradCAM Explanation", "Integrated Gradients Explanation"])
            
            # Switch to the active tab based on session state
            active_tab_index = st.session_state.active_tab_index

            # GradCAM Tab
            with explanation_tabs[0]:
                results = st.session_state.processed_results
                
                # Input for selecting frame to analyze
                st.subheader("GradCAM Explanation")
                st.write("Analyze which regions of individual frames contributed to the anomaly detection decision.")
                
                # Only show frame selection if we have results and predictions
                if results and "predictions" in results:
                    # Get the target FPS from model info
                    target_fps = model_info.get("fps", 1)
                    
                    # Get total number of frames from the video
                    cap = cv2.VideoCapture(results["original_video_path"])
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    original_fps = int(cap.get(cv2.CAP_PROP_FPS))
                    cap.release()
                    
                    # Calculate the number of frames at target FPS
                    duration = total_frames / original_fps
                    total_frames_at_target_fps = int(duration * target_fps)
                    
                    # Add a slider for selecting which frame to analyze
                    frame_idx = st.slider(
                        "Select frame to analyze:", 
                        0, total_frames_at_target_fps - 1, 
                        value=0,
                        help=f"Choose which frame to analyze (at {target_fps} FPS).",
                        key="gradcam_frame_slider"
                    )
                    
                    # Calculate which sequence this frame belongs to
                    window_size = results.get("window_size", 10)
                    sequence_idx = frame_idx // window_size

                    # Button to generate GradCAM for the selected frame
                    gradcam_button = st.button("Generate GradCAM", use_container_width=True)
                    
                    if gradcam_button:
                        # Set active tab to GradCAM (index 0)
                        st.session_state.active_tab_index = 0
                        
                        # Load models if not already loaded
                        with st.spinner("Loading models for GradCAM..."):
                            feature_extractor = load_feature_extractor()
                            prediction_model = load_prediction_model(
                                model_info["path"], 
                                model_info["class_weights"]
                            )
                        
                        # Get the frame from the original video at the correct frame rate
                        cap = cv2.VideoCapture(results["original_video_path"])
                        original_fps = int(cap.get(cv2.CAP_PROP_FPS))
                        
                        # Calculate the actual frame number in the original video
                        time_in_seconds = frame_idx / target_fps
                        actual_frame_number = int(time_in_seconds * original_fps)
                        
                        cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame_number)
                        ret, frame = cap.read()
                        cap.release()
                        
                        if ret:
                            # Convert BGR to RGB
                            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            
                            # Generate GradCAM visualization
                            with st.spinner("Computing GradCAM for selected frame..."):
                                original_frame, gradcam_frame, heatmap = generate_single_frame_gradcam(
                                    frame,
                                    feature_extractor
                                )
                                
                                # Create and display the plot
                                fig = plot_gradcam_explanation(
                                    gradcam_frame,
                                    f"GradCAM for Frame {frame_idx}"
                                )
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Store the results in session state
                                if "gradcam_results" not in st.session_state:
                                    st.session_state.gradcam_results = {}
                                
                                st.session_state.gradcam_results[str(frame_idx)] = {
                                    "gradcam_frame": gradcam_frame,
                                }
                                
                                st.session_state.explanation_generated = True
                                
                                # More technical explanation in an expandable section
                                with st.expander("Interpretation"):
                                    st.write("""
                                    GradCAM (Gradient-weighted Class Activation Mapping) is a technique that highlights the regions in an image that were most important for the model's decision.
                                    
                                    The visualization shows:
                                    - **Red/Yellow regions**: Areas that strongly contributed to detecting an anomaly
                                    - **Blue regions**: Areas that were less important for the anomaly detection
                                    
                                    The intensity of the colors indicates the relative importance of each region in the model's decision-making process.
                                    """)
                        else:
                            st.error("Failed to extract frame from video.")
                    
                    # Display previously generated GradCAM results if available
                    elif "gradcam_results" in st.session_state and str(frame_idx) in st.session_state.gradcam_results:
                        prev_result = st.session_state.gradcam_results[str(frame_idx)]
                        fig = plot_gradcam_explanation(
                            prev_result["gradcam_frame"],
                            f"GradCAM for Frame {frame_idx}"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # More technical explanation in an expandable section
                        with st.expander("Interpretation"):
                            st.write("""
                            GradCAM (Gradient-weighted Class Activation Mapping) is a technique that highlights the regions in an image that were most important for the model's decision.
                            
                            The visualization shows:
                            - **Red/Yellow regions**: Areas that strongly contributed to detecting an anomaly
                            - **Blue regions**: Areas that were less important for the anomaly detection
                            
                            The intensity of the colors indicates the relative importance of each region in the model's decision-making process.
                            """)
                else:
                    st.warning("No results available. Please process a video first.")
            
            # Integrated Gradients Tab
            with explanation_tabs[1]:
                results = st.session_state.processed_results
                
                # Input for selecting sequence to analyze
                st.subheader("Integrated Gradients Explanation")
                st.write("Analyze how individual frames contribute to the anomaly detection decision.")
                
                # Only show sequence selection if we have results and predictions
                if results and "predictions" in results:
                    num_sequences = len(results["predictions"])
                    
                    # Add a slider for selecting which sequence to analyze
                    # Default to the sequence with the highest anomaly score
                    if "predictions" in results:
                        max_score_idx = np.argmax(results["predictions"])
                        sequence_idx = st.slider(
                            "Select sequence to analyze:", 
                            0, num_sequences - 1, 
                            value=int(max_score_idx),
                            help="Choose a sequence index to analyze its contribution to the model's decision."
                        )
                        
                        # Show the anomaly score for the selected sequence
                        selected_score = results["predictions"][sequence_idx]
                        st.info(f"Sequence {sequence_idx} - Anomaly Score: {selected_score:.4f}")
                        
                        # Button to generate integrated gradients for the selected sequence
                        ig_button = st.button("Generate Integrated Gradients", use_container_width=True)
                        
                        if ig_button:
                            # Set active tab to Integrated Gradients (index 1)
                            st.session_state.active_tab_index = 1
                            
                            # Load models if not already loaded
                            with st.spinner("Loading models for integrated gradients..."):
                                feature_extractor = load_feature_extractor()
                                prediction_model = load_prediction_model(
                                    model_info["path"], 
                                    model_info["class_weights"]
                                )
                            
                            # Access the extracted features from the results
                            if "features" not in results:
                                # Extract features if needed
                                with st.spinner("Extracting features from video..."):
                                    # We need to load the original video and extract features
                                    # For now, we'll display an error since we need the features
                                    st.error("Feature extraction data not available in results. Please reprocess the video.")
                            else:
                                # Compute integrated gradients for the selected sequence
                                with st.spinner("Computing integrated gradients for selected sequence..."):
                                    # Extract the sequence from the features
                                    start_idx = sequence_idx
                                    end_idx = start_idx + results["window_size"]
                                    
                                    # Ensure indices are within bounds
                                    if end_idx > len(results["features"]):
                                        start_idx = len(results["features"]) - results["window_size"]
                                        end_idx = len(results["features"])
                                    
                                    sequence = results["features"][start_idx:end_idx]
                                    
                                    # Compute attributions directly on the sequence
                                    attributions, score = compute_attributions(
                                        prediction_model,
                                        sequence,
                                        steps=200
                                    )
                                    
                                    # Create and display the plot
                                    fig = plot_attributions(
                                        attributions,
                                        f"Integrated Gradients for Sequence {sequence_idx}"
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Store the results in session state
                                    if "ig_results" not in st.session_state:
                                        st.session_state.ig_results = {}
                                    
                                    st.session_state.ig_results[sequence_idx] = {
                                        "attributions": attributions.numpy(),
                                        "score": score
                                    }
                                    
                                    st.session_state.ig_explanation_generated = True
                                    
                                    # More technical explanation in an expandable section
                                    with st.expander("Interpretation"):
                                        st.write("""
                                        Integrated Gradients is an explainability technique that attributes the prediction of a deep learning model to its input features.
                                        The bar chart shows which frames in the sequence had the most influence on the model's anomaly decision:
                                        - **Positive values (bars above zero)**: These frames contributed toward detecting an anomaly
                                        - **Negative values (bars below zero)**: These frames contributed toward classifying as normal
                                        - **Larger absolute values**: Greater influence on the final decision
                                        """)
                                
                        # Display previously generated IG results if available
                        elif "ig_results" in st.session_state and sequence_idx in st.session_state.ig_results:
                            prev_result = st.session_state.ig_results[sequence_idx]
                            fig = plot_attributions(
                                prev_result["attributions"],
                                f"Integrated Gradients for Sequence {sequence_idx}"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # More technical explanation in an expandable section
                            with st.expander("Interpretation"):
                                st.write("""
                                Integrated Gradients is an explainability technique that attributes the prediction of a deep learning model to its input features.
                                The bar chart shows which frames in the sequence had the most influence on the model's anomaly decision:
                                - **Positive values (bars above zero)**: These frames contributed toward detecting an anomaly
                                - **Negative values (bars below zero)**: These frames contributed toward classifying as normal
                                - **Larger absolute values**: Greater influence on the final decision
                                """)
                    else:
                        st.warning("No prediction data available. Please process the video first.")
                else:
                    st.warning("No results available. Please process a video first.") 