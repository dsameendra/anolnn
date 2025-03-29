import numpy as np

def generate_overlapping_sequences(features, sequence_length, overlap=None, stride=None):
    """
    Generate overlapping sequences of features.
    
    Parameters:
    - features (list): List of feature vectors extracted from frames.
    - sequence_length (int): Number of frames per sequence.
    - overlap (int, optional): Number of overlapping frames between consecutive sequences.
                            If provided, stride will be calculated as (sequence_length - overlap).
    - stride (int, optional): Step size between consecutive sequences.
                           If provided, it will override any overlap setting.
                           If neither overlap nor stride is provided, stride=1 will be used (maximum overlap).
    
    Returns:
    - List of numpy arrays, each representing a sequence.
    """
    # Determine stride based on parameters
    if stride is None:
        if overlap is None:
            # Default to maximum overlap (stride=1) if neither is specified
            stride = 1
        else:
            # Calculate stride from overlap
            stride = sequence_length - overlap
    
    # Ensure stride is at least 1
    stride = max(1, stride)
    
    # Generate sequences
    sequences = []
    for i in range(0, len(features) - sequence_length + 1, stride):
        sequence = features[i:i+sequence_length]
        sequences.append(np.stack(sequence))
    
    return sequences

def create_non_overlapping_sequences(features, sequence_length):
    """
    Create non-overlapping sequences from a list of feature vectors.
    
    Parameters:
    - features (list): List of feature vectors.
    - sequence_length (int): Number of frames per sequence.
    
    Returns:
    - List of numpy arrays, each representing a sequence.
    """
    return generate_overlapping_sequences(features, sequence_length, overlap=0)

def create_sequences_with_maximum_overlap(features, sequence_length):
    """
    Create sequences with maximum overlap (stride=1) from a list of feature vectors.
    For a list with T frames, produces sequences from frames [0:L], [1:L+1], …, [T-L:T],
    where L is the sequence_length.
    
    Parameters:
    - features (list): List of feature vectors.
    - sequence_length (int): Number of frames per sequence.
    
    Returns:
    - List of numpy arrays, each representing a sequence.
    """
    return generate_overlapping_sequences(features, sequence_length, stride=1)