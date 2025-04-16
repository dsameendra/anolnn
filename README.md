# AnoLNN

Generalisable and Explainable Video Anomaly Detection with Liquid Time-Constant Networks

## Structure

The codebase is organized as follows:

```
anolnn/
├── app.py                      # Main Streamlit application
├── gradcam.py                  # GradCAM visualization implementation
├── feature_extractor.py        # Video frame feature extraction
├── overlapping_sequencing.py   # Sequence generation utilities
├── preprocess.py               # Frame preprocessing utilities
├── process_video.py            # Video processing script
├── model_configs.json          # Model configuration file
├── utils/                      # Utility modules
│   ├── __init__.py             # Package initialization
│   ├── model_loader.py         # Model loading utilities
│   └── video_utils.py          # Video processing utilities
├── models/                     # Model files (not tracked by git)
├── temp/                       # Temporary files (not tracked by git)
└── test_videos/                # Test video files (not tracked by git)
```

## Usage

1. Install requirements with `pip install -r requirements.txt`
2. Run the Streamlit app:

```bash
streamlit run app.py
```

3. Upload a video file through the interface
4. Select a model and process the video
5. View the results and explanations

## Dependencies

- TensorFlow
- OpenCV
- Streamlit
- Plotly
- NumPy
- imageio
