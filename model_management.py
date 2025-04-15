import streamlit as st
import os
import json

def save_model_configs(configs):
    """Save updated model configurations to file"""
    with open("model_configs.json", "w") as f:
        json.dump(configs, f, indent=4)

def model_management_page():
    st.title("Model Management")
    
    # Get model configurations from session state
    model_configs = st.session_state.model_configs
    model_names = list(model_configs.keys())
    
    tab1, tab2 = st.tabs(["View & Edit Models", "Add New Model"])
    
    with tab1:
        st.subheader("Current Models")
        
        # Create a form for each model to allow editing parameters
        for model_name in model_names:
            with st.expander(f"{model_name}", expanded=False):
                model_info = model_configs[model_name]
                
                # Use a form for each model to batch the edits
                with st.form(key=f"edit_form_{model_name}"):
                    # Model path (read-only)
                    st.text_input("Model Path", model_info["path"], disabled=True)
                    
                    # Model description
                    new_description = st.text_area(
                        "Model Description",
                        value=model_info.get("description", ""),
                        help="Provide a brief description of the model's purpose and functionality"
                    )
                    
                    # Model performance metrics
                    st.subheader("Performance Metrics")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(
                            label="Accuracy",
                            value=f"{model_info.get('accuracy', 0.0):.2f}%"
                        )
                    with col2:
                        auc_value = model_info.get("auc_score", 0.0)
                        if auc_value is not None:
                            auc_display = auc_value * 100
                        else:
                            auc_display = 0.0
                        st.metric(
                            label="AUC Score",
                            value=f"{auc_display:.2f}%"
                        )
                    with col3:
                        ap_value = model_info.get("ap_score", 0.0)
                        if ap_value is not None:
                            ap_display = ap_value * 100
                        else:
                            ap_display = 0.0
                        st.metric(
                            label="AP Score",
                            value=f"{ap_display:.2f}%"
                        )
                    
                    # Editable parameters
                    new_threshold = st.slider(
                        "Anomaly Detection Threshold",
                        min_value=0.0, max_value=1.0, value=model_info["threshold"],
                        step=0.01
                    )
                    
                    # Add FPS parameter
                    new_fps = st.number_input(
                        "Target FPS for Frame Extraction",
                        min_value=1, max_value=30,
                        value=model_info.get("fps", 1),  # Default to 1 if not present
                        step=1,
                        help="Frames per second to extract from input videos"
                    )
                    
                    # Class weights
                    st.write("Class Weights")
                    col1, col2 = st.columns(2)
                    with col1:
                        new_weight_normal = st.number_input(
                            "Normal Class Weight", 
                            min_value=0.1, max_value=5.0, 
                            value=model_info["class_weights"][0],
                            step=0.1,
                            format="%.4f"
                        )
                    with col2:
                        new_weight_anomaly = st.number_input(
                            "Anomaly Class Weight", 
                            min_value=0.1, max_value=5.0, 
                            value=model_info["class_weights"][1],
                            step=0.1,
                            format="%.4f"
                        )
                    
                    # Submit button for this model
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        submit = st.form_submit_button("Save Changes")
                    with col2:
                        remove_button = st.form_submit_button("Remove", type="primary", use_container_width=True)
                    
                    if submit:
                        # Update the configuration
                        model_configs[model_name]["threshold"] = new_threshold
                        model_configs[model_name]["fps"] = new_fps
                        model_configs[model_name]["class_weights"] = [new_weight_normal, new_weight_anomaly]
                        model_configs[model_name]["description"] = new_description
                        
                        # Save to file
                        save_model_configs(model_configs)
                        st.success(f"Model '{model_name}' updated successfully!")
                    
                    if remove_button:
                        # Check if it's the only model
                        if len(model_configs) <= 1:
                            st.error("Cannot remove the only model in the system. Please add another model first.")
                        else:
                            # Remove model file if it exists
                            try:
                                if os.path.exists(model_info["path"]):
                                    os.remove(model_info["path"])
                            except Exception as e:
                                st.warning(f"Could not delete model file: {e}")
                            
                            # Remove from configurations
                            del model_configs[model_name]
                            
                            # Save updated configurations
                            save_model_configs(model_configs)
                            
                            # Update session state
                            st.session_state.model_configs = model_configs
                            
                            st.success(f"Model '{model_name}' removed successfully!")
                            st.rerun()  # Refresh the page to show updated model list
    
    with tab2:
        st.subheader("Add New Model")
        
        with st.form(key="add_model_form"):
            # Basic information
            new_model_name = st.text_input("Model Name")
            
            # Model description
            new_model_description = st.text_area(
                "Model Description",
                help="Provide a brief description of the model's purpose and functionality"
            )
            
            # Model file upload
            model_file = st.file_uploader("Upload Model File", type=["keras", "h5"])
            
            # Model performance metrics
            st.subheader("Performance Metrics")
            col1, col2, col3 = st.columns(3)
            with col1:
                new_model_accuracy = st.number_input(
                    "Accuracy (%)",
                    min_value=0.0, max_value=100.0,
                    value=0.0,
                    format="%.2f"
                )
            with col2:
                new_model_auc = st.number_input(
                    "AUC Score (%)",
                    min_value=0.0, max_value=100.0,
                    value=0.0,
                    format="%.2f"
                )
            with col3:
                new_model_ap_score = st.number_input(
                    "AP Score (%)",
                    min_value=0.0, max_value=100.0,
                    value=0.0,
                    format="%.2f"
                )
            
            # Parameters
            new_model_threshold = st.slider(
                "Anomaly Detection Threshold",
                min_value=0.0, max_value=1.0, value=0.5,
                step=0.01
            )
            
            # Add FPS parameter for new models
            new_model_fps = st.number_input(
                "Target FPS for Frame Extraction",
                min_value=1, max_value=30,
                value=1,
                step=1,
                help="Frames per second to extract from input videos"
            )
            
            # Class weights
            st.write("Class Weights")
            col1, col2 = st.columns(2)
            with col1:
                new_model_weight_normal = st.number_input(
                    "Normal Class Weight", 
                    min_value=0.1, max_value=5.0, 
                    value=0.5,
                    step=0.1
                )
            with col2:
                new_model_weight_anomaly = st.number_input(
                    "Anomaly Class Weight", 
                    min_value=0.1, max_value=5.0, 
                    value=2.0,
                    step=0.1
                )
            
            # Submit button
            submit_new = st.form_submit_button("Add Model")
            
            if submit_new:
                if not new_model_name or not model_file:
                    st.error("Please provide a model name and upload a model file.")
                elif new_model_name in model_configs:
                    st.error(f"A model with the name '{new_model_name}' already exists.")
                else:
                    # Create models directory if it doesn't exist
                    os.makedirs("models", exist_ok=True)
                    
                    # Save the uploaded model file
                    model_path = os.path.join("models", f"{new_model_name.replace(' ', '_')}.keras")
                    with open(model_path, "wb") as f:
                        f.write(model_file.getbuffer())
                    
                    # Add to configurations
                    model_configs[new_model_name] = {
                        "path": model_path,
                        "threshold": new_model_threshold,
                        "fps": new_model_fps,
                        "class_weights": [new_model_weight_normal, new_model_weight_anomaly],
                        "description": new_model_description,
                        "accuracy": new_model_accuracy,
                        "auc_score": new_model_auc / 100.0,  # Convert to 0-1 range for storage
                        "ap_score": new_model_ap_score / 100.0,  # Convert to 0-1 range for storage
                    }
                    
                    # Save to file
                    save_model_configs(model_configs)
                    
                    # Update session state
                    st.session_state.model_configs = model_configs
                    
                    st.success(f"Model '{new_model_name}' added successfully!") 