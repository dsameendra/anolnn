
import numpy as np

def generate_overlapping_sequences(features, sequence_length, overlap):
    """
    Generate overlapping sequences of features.
    
    Parameters:
    - features: List of feature vectors extracted from frames.
    - sequence_length: Number of frames per sequence.
    - overlap: Number of overlapping frames between consecutive sequences.
    
    Returns:
    - List of numpy arrays, each representing a sequence.
    """
    stride = sequence_length - overlap
    sequences = []
    for i in range(0, len(features) - sequence_length + 1, stride):
        sequence = features[i:i+sequence_length]
        sequences.append(np.array(sequence))
    return sequences