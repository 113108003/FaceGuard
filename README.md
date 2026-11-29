
# FaceGuard – AI Lip-Touch Detection System

## Project Introduction

FaceGuard is a webcam-based detection system designed to help users become aware of unconscious lip-touching habits.

Using computer vision, the system detects hand movements near the lips and provides visual and audio reminders when fingertips get too close.

## Motivation

Many people unconsciously touch or pick at their lips without noticing. FaceGuard aims to help users become more aware of this behavior through real-time detection and reminders.

## Features

- Real-time webcam detection
- Hand landmark detection
- Face and lip landmark detection
- Distance-based warning system
- Visual and audio reminders

## Technologies

- Python
- OpenCV
- MediaPipe
- Pygame

## Project Structure

```text
FaceGuard/
├── main.py
├── detection.py
├── warning.wav
├── models/
│   ├── hand_landmarker.task
│   └── face_landmarker.task
└── README.md
```

## How to Run

1. Install Python.
2. Install the required packages:

```bash
pip install opencv-python mediapipe==0.10.35 numpy pygame
```

3. Run the program:

```bash
python main.py
```

4. Allow webcam access when prompted.

## Note

FaceGuard is a personal awareness and reminder project. It is not a medical diagnostic or treatment tool.

## Author

Created as a personal AI and computer vision project.
