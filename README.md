# AnoLNN: Generalisable and Explainable VAD with LTC

AnoLNN is an advanced video anomaly detection system that leverages Liquid Time-Constant Networks (LTCs) and deep feature representations to identify unusual events in video footage. With a focus on explainability and generalisability, this framework is suitable for various security applications including surveillance, traffic monitoring, and public safety.

## Features

- **Multi-Model Support**: Includes pre-trained models for various anomaly types (arson, explosions, fighting, road accidents, etc.)
- **Interactive UI**: Built with Streamlit for easy video uploading, processing, and results visualization
- **Explainable AI**: Utilizes Grad-CAM and Integrated Gradients to highlight regions influencing model decisions
- **Adjustable Sensitivity**: Configurable anomaly detection thresholds for different use cases
- **Comprehensive Visualizations**: Anomaly score plots and heatmap overlays for intuitive interpretation

## Installation

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU recommended for optimal performance

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/anolnn.git
   cd anolnn
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install additional system dependencies:
   ```bash
   # For Ubuntu/Debian
   apt-get install ffmpeg

   # For macOS
   brew install ffmpeg
   ```

## Usage

### Running the Application

1. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Open your browser and navigate to the provided URL (typically http://localhost:8501)

### Using the Interface

1. **Anomaly Detection**:
   - Upload a video file or select from test videos
   - Choose an anomaly detection model
   - Adjust the detection threshold if needed
   - Click "Process Video" to analyze

2. **Results Interpretation**:
   - View the anomaly score timeline
   - Play the video with highlighted anomalous regions
   - Explore explainability visualizations (Grad-CAM/Integrated Gradients)

3. **Model Management**:
   - Add, remove, or modify models
   - Adjust thresholds for existing models

## Dependencies

- TensorFlow (≥2.0)
- Streamlit (1.37.0)
- OpenCV (≥4.5.0)
- NumPy (≥1.21.0)
- Plotly (≥5.0.0)
- Imageio (≥2.9.0)
- Pillow (≥10.3.0)
- Neural Circuit Policies (NCPS)

## Project Structure

```
anolnn/
├── app.py                      # Main Streamlit application
├── anomaly_detection.py        # Core anomaly detection functionality
├── feature_extractor.py        # Video frame feature extraction
├── gradcam.py                  # GradCAM visualization implementation
├── integrated_gradients.py     # Integrated Gradients implementation
├── info.py                     # Information page content
├── model_management.py         # Model configuration management
├── overlapping_sequencing.py   # Sequence generation utilities
├── preprocess.py               # Frame preprocessing utilities
├── process_video.py            # Video processing script
├── model_configs.json          # Model configuration file
├── utils/                      # Utility modules
│   ├── __init__.py             # Package initialization
│   ├── model_loader.py         # Model loading utilities
│   └── video_utils.py          # Video processing utilities
├── models/                     # Model files
├── temp/                       # Temporary files
└── test_videos/                # Test video files
```

## License

This project is licensed under the terms of the license included in the repository.

## Citation

If you use AnoLNN in your research, please cite:

```
@software{anolnn2025,
  author = {Dumindu Withanage},
  title = {AnoLNN: Generalisable and Explainable Video Anomaly Detection},
  year = {2025},
  url = {https://github.com/dsameendra/anolnn}
}
```

## Acknowledgments

- [Liquid Time-Constant Networks](https://github.com/raminmh/liquid_time_constant_networks)
- [Neural Circuit Policies](https://github.com/mlech26l/ncps)
- [UCF Crime Dataset](https://www.crcv.ucf.edu/projects/real-world/)
