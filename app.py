import streamlit as st
import os
import sys
import json

# Add utils to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import pages from root directory instead of pages folder
from anomaly_detection import anomaly_detection_page
from info import info_page
from model_management import model_management_page, save_model_configs

# Import utility functions
from utils.model_loader import load_model_configs

# Initialize session state variables
if 'processed_results' not in st.session_state:
    st.session_state.processed_results = None
if 'explanation_generated' not in st.session_state:
    st.session_state.explanation_generated = False
if 'just_processed' not in st.session_state:
    st.session_state.just_processed = False
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Anomaly Detection"

# Load model configurations
if 'model_configs' not in st.session_state:
    model_configs = load_model_configs()
    st.session_state.model_configs = model_configs
else:
    model_configs = st.session_state.model_configs

# Main app logic
def main():
    # Sidebar for navigation
    with st.sidebar:
        st.title("AnoLNN")
        st.caption("Video Anomaly Detection")
        
        # Model selection
        st.subheader("Model Selection")
        model_names = list(model_configs.keys())
        selected_model = st.selectbox("Select Model", model_names)
        st.session_state.selected_model = selected_model
        
        # Display model info
        model_info = model_configs[selected_model]
        st.info(f"""
        **Model**: {selected_model}
        **Threshold**: {model_info['threshold']}
        **Class Weights**: {model_info['class_weights']}
        """)
        
        st.divider()
        
        # Navigation - updated pages and names
        st.subheader("Navigation")
        page_names = ["Anomaly Detection", "Information", "Model Management"]
        page = st.radio("Go to", page_names, index=page_names.index(st.session_state.current_page))
        st.session_state.current_page = page

    # Display the selected page
    if page == "Anomaly Detection":
        anomaly_detection_page()
    elif page == "Information":
        info_page()
    elif page == "Model Management":
        model_management_page()

if __name__ == "__main__":
    main() 