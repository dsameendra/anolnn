import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras import backend as K
import json
import os
import streamlit as st

def focal_loss_with_class_weight(class_weights, gamma=2.0):
    """
    Creates a focal loss function with class weights.
    
    Args:
        class_weights (list): Weights for each class [weight_class_0, weight_class_1]
        gamma (float): Focusing parameter for focal loss
        
    Returns:
        loss_fn: A loss function to use with Keras models
    """
    def loss(y_true, y_pred):
        epsilon = K.epsilon()  # Small constant to avoid log(0)
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)  # Clip predictions
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)  # Compute p_t
        weight = y_true * class_weights[1] + (1 - y_true) * class_weights[0]
        focal_weight = weight * K.pow(1 - pt, gamma)  # Combine with focal term
        return K.mean(-focal_weight * K.log(pt))  # Compute loss
    return loss

@st.cache_resource
def load_feature_extractor():
    """
    Load and cache the ResNet50 feature extractor.
    
    Returns:
        model: ResNet50 model with avg pooling for feature extraction
    """
    return ResNet50(weights='imagenet', include_top=False, pooling='avg')

def load_model_configs(config_path="model_configs.json"):
    """
    Load model configurations from JSON file.
    
    Args:
        config_path (str): Path to the model configuration file
        
    Returns:
        dict: Dictionary containing model configurations
    """
    with open(config_path, "r") as f:
        return json.load(f)

def load_prediction_model(model_path, class_weights, gamma=2.0):
    """
    Load a prediction model with custom loss function.
    
    Args:
        model_path (str): Path to the model file
        class_weights (list): Weights for each class [weight_class_0, weight_class_1]
        gamma (float): Focusing parameter for focal loss
        
    Returns:
        model: Loaded Keras model
    """
    loss_fn = focal_loss_with_class_weight(class_weights, gamma)
    return load_model(model_path, custom_objects={'loss': loss_fn}) 