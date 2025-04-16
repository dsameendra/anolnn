import streamlit as st

def info_page():
    st.title("Information")
    
    # Create tabs for different sections
    tab1, tab2 = st.tabs(["About Anomalies", "Model Architecture"])
    
    # Tab 1: About Anomalies (from the original about_anomalies_page)
    with tab1:        
        st.write("""
        ## What is an Anomaly?

        In the context of video anomaly detection, an anomaly refers to any unexpected event or behaviour that deviates from established patterns of normalcy within a video stream. These anomalies may include accidents, sudden movements, abnormal object appearances, or contextually inappropriate actions. Identifying such deviations is critical in domains such as surveillance, traffic monitoring, and safety systems.

        ## How AnoLNN Detects Anomalies

        **AnoLNN** is a generalisable and explainable framework that leverages **Liquid Time-Constant Networks (LTCs)** and **deep feature representations** to detect anomalies in video data. The detection pipeline involves:

        1. **Feature Extraction**  
        Spatial features are extracted from individual video frames using a convolutional neural network (ResNet50), capturing essential visual patterns.

        2. **Temporal Sequence Modelling**  
        Sequences of these extracted features are fed into an LTC-based model to learn complex spatio-temporal dependencies and identify deviations from normal behaviour.

        3. **Anomaly Scoring**  
        Each video sequence is assigned an anomaly score based on prediction errors or classification confidence, enabling the detection of unusual events.

        4. **Explainability**  
        To improve interpretability, **Grad-CAM** and **Integrated Gradients** are applied, highlighting the spatial and temporal regions that most influenced the model’s decision.
        """)
        
        st.info("The anomaly detection threshold is adjustable for each model, allowing fine-tuning based on specific requirements.")
    
    # Tab 2: Model Architecture (from the original model_architecture_page)
    with tab2:        
        st.write("""
        ## Model Architecture

        ### Liquid Time-Constant Networks (LTCs)

        **AnoLNN** employs **Liquid Time-Constant Networks (LTCs)**, a cutting-edge recurrent neural architecture inspired by the dynamic behavior of biological neurons. LTCs bridge the gap between traditional RNNs and more biologically plausible models like Liquid State Machines, offering a lightweight and interpretable mechanism for temporal data processing.

        Unlike standard RNNs or LSTMs, LTCs model continuous-time dynamics using differential equations with **adaptive time constants**, enabling the network to learn how information should decay or persist over time. This flexibility makes LTCs particularly effective for capturing long-range dependencies and irregular temporal patterns in video data.

        ---

        ### Architecture Components

        #### Feature Extraction

        - **ResNet50 Backbone**  
        A pre-trained **ResNet50** model is used to extract high-level spatial features from each video frame. ResNet’s deep residual learning structure allows the model to capture rich visual representations without vanishing gradients.

        - **TimeDistributed Wrapper**  
        The CNN is wrapped in a TimeDistributed layer to independently apply the same ResNet50 model across each frame in the input sequence, ensuring temporal consistency.

        - **Average Pooling Layer**  
        Applies global average pooling to reduce the dimensionality of feature maps (from 2048-D per frame to a smaller vector), improving computational efficiency and reducing overfitting risk.

        ---

        #### ⏱️ Temporal Sequence Modelling

        - **Overlapping Sequences**  
        Input video data is broken into overlapping windows (10-frame sequences) to preserve temporal continuity and increase the number of training samples.

        - **LTC Layer**  
        The core temporal processing component, this layer learns time-evolving patterns in the feature sequences. Its adaptive wiring (via `AutoNCP`) enables task-specific configuration, optimizing both performance and resource usage.

        - **Batch Normalization & Dropout**  
        Applied after the LTC layer and dense layers to stabilise training and reduce overfitting. Dropout rates are tuned based on validation performance.

        - **Fully Connected Layers**  
        A series of dense layers refine the LTC-processed features, culminating in a final **sigmoid-activated neuron** that outputs a probability score indicating the presence of an anomaly.

        ---

        ### Training Methodology

        - **Focal Loss**  
        To address the severe class imbalance typical in anomaly detection tasks, the model uses a **Modified Focal Loss**, which down-weights easy-to-classify examples and emphasizes learning from harder, misclassified instances.

        - **Transfer Learning**  
        The ResNet50 backbone is pre-trained on ImageNet and fine-tuned on the task-specific dataset. This accelerates convergence and improves generalisation, especially when working with limited labelled data.

        - **Optimizer & Learning Rate**  
        The model is trained using the **Adam optimizer** with a learning rate of 1e-4 and epsilon set to avoid division by zero. Early stopping and learning rate scheduling are employed to avoid overfitting and improve convergence.

        ---
        ### Explainability Techniques
        - **Grad-CAM**
        Grad-CAM is used to visualize the regions of the input video frames that most influence the model's predictions. By generating heatmaps, it highlights areas of interest, providing insights into the model's decision-making process.
        - **Integrated Gradients**
        Integrated Gradients is another technique employed to attribute the model's predictions to specific input features. It computes the gradients of the model's output with respect to the input, allowing for a deeper understanding of feature importance.
                 
        """) 