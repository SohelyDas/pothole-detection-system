# Pothole Detection System

A YOLOv8-based computer vision application that detects potholes in road images and videos using deep learning.

## Overview

The Pothole Detection System uses a trained YOLOv8 model to identify potholes in road scenes. It helps analyze road conditions by detecting potholes, displaying detection confidence, and estimating pothole severity based on their relative size.

## Features

- **Pothole Detection:** Detect potholes in uploaded road images.
- **Video Detection:** Analyze road videos for pothole identification.
- **Confidence Scores:** Display the model's confidence for each detection.
- **Severity Classification:** Categorize detected potholes as Minor, Moderate, or Severe based on their relative area.
- **Visual Results:** Display annotated images with detection boxes and labels.
- **Interactive Interface:** Use a Streamlit-based interface to upload and analyze road media.

## Technology Stack

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- NumPy
- Deep Learning / Computer Vision

## Project Structure

```text
pothole-detection-system/
│
├── app.py                 # Streamlit application
├── detect.py              # Pothole detection logic
├── models/
│   └── best.pt            # Trained YOLOv8 model
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
└── venv/                  # Python virtual environment
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SohelyDas/pothole-detection-system.git
```

### 2. Navigate to the project directory

```bash
cd pothole-detection-system
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## How It Works

1. Upload a road image or video through the application.
2. The YOLOv8 model processes the input.
3. The system identifies potential potholes.
4. Detection confidence scores are calculated.
5. Detected potholes are assigned severity levels based on their relative area.
6. The application displays the annotated results.

## Severity Classification

The system estimates severity using the proportion of the image covered by a detected pothole:

| Severity | Area Ratio |
|---|---|
| Minor | Up to 5% |
| Moderate | Above 5% to 15% |
| Severe | Above 15% |

*Note: This is an image-based estimate, not a direct measurement of pothole depth or road damage.*

## Model Information

- **Model:** YOLOv8
- **Task:** Pothole detection
- **Weights:** `models/best.pt`
- **Input Size:** 640 × 640 pixels (default)

Detection results depend on image quality, lighting, camera angle, and the training data.

## Future Improvements

- Improve detection accuracy with a larger and more diverse dataset.
- Reduce false positives and missed detections.
- Add real-time pothole detection using a camera.
- Integrate GPS coordinates for pothole location tracking.
- Generate road condition reports and analytics.

## Author

**Sohely Das**

GitHub: [SohelyDas](https://github.com/SohelyDas)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
