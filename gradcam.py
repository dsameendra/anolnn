import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
import plotly.graph_objects as go

def apply_gradcam_overlay(img, heatmap, alpha=0.4):
    """
    Apply a GradCAM heatmap overlay onto an image.
    
    Args:
        img (np.array): The original image array in RGB.
        heatmap (np.array): The GradCAM heatmap.
        alpha (float): Transparency factor for the heatmap overlay.

    Returns:
        overlay_img (np.array): The resulting image with GradCAM overlay.
    """
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Invert the heatmap values (1 - heatmap) to fix color inversion
    heatmap_inverted = 1 - heatmap_resized
    heatmap_inverted = np.uint8(255 * heatmap_inverted)
    
    # Apply COLORMAP_JET to the inverted heatmap
    heatmap_colored = cv2.applyColorMap(heatmap_inverted, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)  # Convert to RGB
    
    # Convert input image to RGB if needed
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_rgb = img  # Assume input is already RGB
    else:
        img_rgb = img
        
    overlay_img = cv2.addWeighted(heatmap_colored, alpha, img_rgb, 1 - alpha, 0)
    return overlay_img

def compute_gradcam_heatmap(img_array, model, last_conv_layer_name="conv5_block3_out", pred_index=None):
    """
    Compute a GradCAM heatmap for a preprocessed image.

    Args:
        img_array (np.array): Preprocessed image array of shape (1, height, width, channels).
        model (tf.keras.Model): The CNN model.
        last_conv_layer_name (str): Name of the target convolutional layer.
        pred_index (int, optional): Index of the target class for which to compute gradients.
                                    If None, the class with the highest prediction is used.

    Returns:
        heatmap (np.array): The GradCAM heatmap as a numpy array normalized between 0 and 1.
    """
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val == 0:
        return heatmap.numpy()
    heatmap /= max_val
    return heatmap.numpy()

def generate_single_frame_gradcam(frame, feature_extractor, last_conv_layer_name="conv5_block3_out", alpha=0.4):
    """
    Generate GradCAM visualization for a single frame.
    
    Args:
        frame (np.array): Input frame in RGB format
        feature_extractor (tf.keras.Model): Feature extraction model
        last_conv_layer_name (str): Name of the last convolutional layer
        alpha (float): Transparency of the GradCAM overlay
        
    Returns:
        tuple: (original_frame, gradcam_frame, heatmap)
    """
    # Prepare image for GradCAM
    img_batch = np.expand_dims(frame.astype("float32"), axis=0)
    img_preprocessed = preprocess_input(img_batch)
    
    # Generate GradCAM heatmap
    heatmap = compute_gradcam_heatmap(img_preprocessed, feature_extractor, last_conv_layer_name)
    
    # Apply overlay
    overlay_img = apply_gradcam_overlay(frame, heatmap, alpha)
    
    return frame, overlay_img, heatmap

def plot_gradcam_explanation(gradcam_frame, title="GradCAM Explanation"):
    """
    Create a Plotly figure showing the GradCAM overlay.
    
    Args:
        original_frame (np.array): Original input frame
        gradcam_frame (np.array): Frame with GradCAM overlay
        heatmap (np.array): Raw heatmap values
        title (str): Plot title
        
    Returns:
        Plotly figure object
    """
    # Create figure with just the GradCAM overlay
    fig = go.Figure()
    
    # Add GradCAM overlay
    fig.add_trace(
        go.Image(z=gradcam_frame)
    )
    
    # Update layout
    fig.update_layout(
        title=title,
        height=650,
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )
    
    return fig