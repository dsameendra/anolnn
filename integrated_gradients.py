import tensorflow as tf
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

def integrated_gradients(model, input_tensor, baseline=None, steps=200, target_index=0):
    """
    Compute Integrated Gradients for the given model and input.
    
    Args:
        model: TensorFlow model
        input_tensor: Input tensor with shape (1, time_steps, features)
        baseline: Baseline tensor, defaults to zeros
        steps: Number of interpolation steps
        target_index: Index of the target output to compute gradients for
        
    Returns:
        Integrated gradients tensor with shape (1, time_steps, features)
    """
    if baseline is None:
        baseline = tf.zeros_like(input_tensor)

    # Remove the batch dimension for interpolation
    input_no_batch = tf.squeeze(input_tensor, axis=0)
    baseline_no_batch = tf.squeeze(baseline, axis=0)

    # Create interpolation coefficients
    alphas = tf.linspace(0.0, 1.0, steps + 1)
    alphas = tf.reshape(alphas, (steps + 1, 1, 1))

    input_expanded = tf.expand_dims(input_no_batch, axis=0)
    baseline_expanded = tf.expand_dims(baseline_no_batch, axis=0)

    # Interpolate inputs between baseline and the actual input
    interpolated_inputs = baseline_expanded + alphas * (input_expanded - baseline_expanded)

    with tf.GradientTape() as tape:
        tape.watch(interpolated_inputs)
        predictions = model(interpolated_inputs)
        target_predictions = predictions[:, target_index]

    grads = tape.gradient(target_predictions, interpolated_inputs)
    avg_grads = (grads[:-1] + grads[1:]) / 2.0
    integrated_grad = tf.reduce_mean(avg_grads, axis=0) * (input_no_batch - baseline_no_batch)
    integrated_grad = tf.expand_dims(integrated_grad, axis=0)
    return integrated_grad

def compute_attributions(model, sequence, steps=200, target_index=0):
    """
    Compute integrated gradients attributions for a sequence.
    
    Args:
        model: TensorFlow prediction model
        sequence: Input sequence tensor with shape (time_steps, features)
        steps: Number of steps for integrated gradients
        target_index: Index of the target output to compute gradients for
        
    Returns:
        Tuple of (attributions tensor, anomaly score for the sequence)
    """
    # Reshape to match model input shape (add batch dimension)
    sequence_input = tf.expand_dims(sequence, axis=0)
    
    # Compute integrated gradients
    attributions = integrated_gradients(model, sequence_input, steps=steps, target_index=target_index)
    
    # Get the prediction/anomaly score for this sequence
    anomaly_score = model(sequence_input).numpy()[0, target_index]
    
    return attributions, anomaly_score

def plot_attributions(attributions, title="Integrated Gradients Attributions"):
    """
    Create a Plotly figure visualizing the attributions per frame.
    
    Args:
        attributions: Tensor with shape (1, time_steps, features) or (time_steps, features)
        title: Plot title
        
    Returns:
        Plotly figure object
    """
    # Ensure attributions are in numpy format and handle different shapes
    if isinstance(attributions, tf.Tensor):
        attributions_np = attributions.numpy()
    else:
        attributions_np = attributions
    
    if len(attributions_np.shape) == 3:
        attributions_np = attributions_np[0]  # Remove batch dimension if present
    
    # Average attributions across features for each time step
    frame_attributions = np.mean(attributions_np, axis=1)
    
    # Create a bar chart
    fig = px.bar(
        x=list(range(len(frame_attributions))),
        y=frame_attributions,
        labels={"x": "Frame Index in Sequence", "y": "Integrated Gradients Attribution"},
        title=title
    )
    
    # Add a horizontal line at y=0 for reference
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    
    # Customize layout
    fig.update_layout(
        xaxis_title="Frame Index in Sequence",
        yaxis_title="Integrated Gradients Attribution",
        title=title,
        showlegend=False
    )
    
    return fig 