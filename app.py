import streamlit as st
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from anomaly_detection import anomaly_detection_page
from info import info_page
from model_management import model_management_page, save_model_configs
from utils.model_loader import load_model_configs

# initialize session state variables
if 'processed_results' not in st.session_state:
    st.session_state.processed_results = None
if 'explanation_generated' not in st.session_state:
    st.session_state.explanation_generated = False
if 'just_processed' not in st.session_state:
    st.session_state.just_processed = False
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Anomaly Detection"

# load model configurations
if 'model_configs' not in st.session_state:
    model_configs = load_model_configs()
    st.session_state.model_configs = model_configs
else:
    model_configs = st.session_state.model_configs

def main():
    # sidebar for navigation
    with st.sidebar:
        st.title("AnoLNN")
        st.caption("Video Anomaly Detection")
        
        # model selection
        st.subheader("Model Selection")
        model_names = list(model_configs.keys())
        selected_model = st.selectbox("Select Model", model_names)
        st.session_state.selected_model = selected_model
        
        # display sleected model info
        model_info = model_configs[selected_model]
        st.info(f"""
        **Selected Model**: {selected_model}\n
        **Threshold**: {model_info['threshold']}
        """)
        
        st.divider()
        
        st.subheader("Navigation")
        page_names = ["Anomaly Detection", "Model Management", "Information"]
        page = st.radio("Go to", page_names, index=page_names.index(st.session_state.current_page))
        st.session_state.current_page = page

    if page == "Anomaly Detection":
        anomaly_detection_page()
    elif page == "Model Management":
        model_management_page()
    elif page == "Information":
        info_page()

if __name__ == "__main__":
    main() 