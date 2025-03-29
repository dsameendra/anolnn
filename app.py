import streamlit as st
import tempfile
import plotly.express as px
import os
import sys
import numpy as np

# Add utils to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import utility functions
from utils.model_loader import load_feature_extractor, load_model_configs, load_prediction_model
from utils.video_utils import process_video_analysis, generate_explanation

# Function to display detection results
def display_detection_results(results, threshold, key_suffix=""):
    """
    Display anomaly detection results in the Streamlit app.
    
    Args:
        results: Dictionary containing detection results
        threshold: Anomaly detection threshold
        key_suffix: Suffix to add to element keys for uniqueness
    """
    # Display anomaly score and prediction
    st.write(f"**Aggregated Anomaly Score:** {results['aggregated_score']:.4f}")
    st.write(f"**Prediction:** {results['result_label']}")
    
    # Display the labeled video
    st.write("### Labeled Video")
    st.video(results["labeled_video_path"])
    
    # Plot anomaly scores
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
    st.plotly_chart(fig, key=f"anomaly_plot{key_suffix}")

# Initialize session state for storing processing results
if 'processed_results' not in st.session_state:
    st.session_state.processed_results = None
if 'explanation_generated' not in st.session_state:
    st.session_state.explanation_generated = False
if 'just_processed' not in st.session_state:
    st.session_state.just_processed = False

# App title and description
st.title("AnoLNN")
st.write("Generalisable and Explainable Video Anomaly Detection with Liquid Time-Constant Networks")

# Load model configurations
model_configs = load_model_configs()
model_names = list(model_configs.keys())

# Model selection
selected_model_name = st.selectbox("Select a model for anomaly detection:", model_names)
model_info = model_configs[selected_model_name]
model_path = model_info["path"]
threshold = model_info["threshold"]
class_weights = model_info["class_weights"]

# Load models
feature_extractor = load_feature_extractor()
prediction_model = load_prediction_model(model_path, class_weights)

# File upload
st.write("Upload a video file to process it and predict anomaly scores.")
uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save the uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    # Display uploaded video
    st.video(video_path)

    # Process Video button
    process_button = st.button("Process Video")
    
    if process_button:
        # Reset explanation state when processing a new video
        st.session_state.explanation_generated = False
        st.session_state.just_processed = True
        
        # Process video and get results
        results = process_video_analysis(
            video_path, 
            prediction_model, 
            feature_extractor, 
            threshold
        )
        
        # Store results in session state for later use
        st.session_state.processed_results = results
        
        if not results["success"]:
            st.error(results["message"])
        else:
            # Display results using the common function
            display_detection_results(results, threshold, "_initial")
    else:
        # Reset the just_processed flag if the button wasn't clicked
        st.session_state.just_processed = False

    # Display detection results if they exist and we didn't just process the video
    if (st.session_state.processed_results and 
        st.session_state.processed_results["success"] and 
        not st.session_state.just_processed):
        display_detection_results(st.session_state.processed_results, threshold, "_persistent")

    # Show "Generate Explanation" button only if video has been processed and explanation not generated yet
    if st.session_state.processed_results and not st.session_state.explanation_generated:
        explanation_button = st.button("Generate Explanation")
        if explanation_button:
            results = st.session_state.processed_results
            
            # Generate GradCAM visualization
            gradcam_video_path = generate_explanation(
                results["original_video_path"],
                feature_extractor,
                prediction_model,
                results["window_size"],
                results["target_fps"]
            )
            
            # Update the results with the explanation path
            st.session_state.processed_results["gradcam_video_path"] = gradcam_video_path
            st.session_state.explanation_generated = True
            
            # Display the GradCAM visualization
            st.write("### GradCAM Visualization")
            st.video(gradcam_video_path)
            st.success("Explanation generated successfully!")
    
    # Show the explanation if it's already been generated
    elif st.session_state.processed_results and st.session_state.explanation_generated:
        # Display the GradCAM visualization
        st.write("### GradCAM Visualization")
        st.video(st.session_state.processed_results["gradcam_video_path"]) 