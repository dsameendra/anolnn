import streamlit as st

def info_page():
    st.title("AnoLNN - Information Center")
    
    # Create tabs for different sections
    tab1, tab2 = st.tabs(["About Anomalies", "Model Architecture"])
    
    # Tab 1: About Anomalies (from the original about_anomalies_page)
    with tab1:
        st.header("Understanding Video Anomalies")
        
        st.write("""
        ## What is an Anomaly?
        
        In video analysis, an anomaly refers to an unexpected event or behavior that deviates from what is considered normal. 
        These can include accidents, crimes, unusual behavior, or any event that doesn't follow regular patterns.
        
        ## Types of Video Anomalies
        
        1. **Appearance Anomalies**: Unusual objects or visual elements in a scene
        2. **Motion Anomalies**: Unusual movements or trajectory patterns
        3. **Interaction Anomalies**: Unusual interactions between objects or people
        4. **Contextual Anomalies**: Actions that are abnormal in a specific context
        
        ## How AnoLNN Detects Anomalies
        
        AnoLNN uses Liquid Time-Constant Networks (LTCs) combined with deep feature extraction to:
        
        1. Extract visual features from video frames
        2. Process sequences of features to understand temporal patterns
        3. Assign anomaly scores to video segments
        4. Provide visual explanations using GradCAM visualization
        """)
        
        st.info("The anomaly detection threshold is adjustable for each model, allowing fine-tuning based on specific requirements.")
    
    # Tab 2: Model Architecture (from the original model_architecture_page)
    with tab2:
        st.header("Model Architecture")
        
        st.write("""
        ## Liquid Time-Constant Networks (LTCs)
        
        AnoLNN leverages Liquid Time-Constant Networks, a novel neural architecture that combines the advantages of:
        
        1. **Recurrent Neural Networks (RNNs)**: For processing sequential data
        2. **Liquid State Machines**: For adaptive temporal dynamics
        
        LTCs model neuronal dynamics with exponential decays and adaptive time constants, making them particularly suitable for processing temporal data like video sequences.
        """)
        
        st.subheader("Architecture Components")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("""
            ### Feature Extraction
            - **ResNet50 Backbone**: Pre-trained deep CNN for visual feature extraction
            - **Average Pooling**: Dimension reduction for efficient processing
            """)
        
        with col2:
            st.write("""
            ### Temporal Processing
            - **LTC Layers**: Process temporal information with adaptive time constants
            - **Fully Connected Layers**: Final classification for anomaly detection
            """)
        
        st.subheader("Training Methodology")
        st.write("""
        The models are trained using:
        
        1. **Focal Loss**: To handle class imbalance (normal vs. anomalous frames)
        2. **Class Weighting**: To further address imbalanced datasets
        3. **Transfer Learning**: Leveraging pre-trained networks for robust feature extraction
        """) 