
# CSC173 Deep Computer Vision Project Proposal
**Student:** Neil Anthony Balbutin, 2023-0783  
**Date:** Dec. 14 2026

## 1. Project Title 
FireWatch: Real-Time Fire and Smoke Detection from CCTV Footage Using YOLOv8

## 2. Problem Statement
Fires in the Philippines are often detected late, after they have already spread; the Bureau of Fire Protection recorded 18,256 fire incidents nationwide in 2024. Conventional smoke and heat detectors react only when smoke or heat reaches a ceiling sensor, do not work in open or outdoor areas, and give responders no picture of the scene. Meanwhile, CCTV cameras are already common in barangays, schools, markets, and businesses, but their footage is rarely watched live. This project uses computer vision to detect fire and smoke directly in camera footage and raise an early alert, turning existing CCTV into a low-cost fire warning system.

## 3. Objectives
- Develop and train a YOLOv8n object detection model that locates fire and smoke in images and video, targeting an mAP@50 of at least 0.70 on the held-out test set, with per-class precision and recall reported.
- Implement a complete training pipeline including data preprocessing, model training, validation, and evaluation.
- Apply the trained model to video with a simple alarm rule (fire or smoke seen in at least 10 of the last 15 frames) to reduce false alarms from single-frame mistakes.

## 4. Dataset Plan
- Source: [D-Fire dataset](https://github.com/gaiasd/DFireDataset) (Gaia Solutions on Demand), 21,527 images with YOLO-format bounding boxes: 1,164 fire only, 5,867 smoke only, 4,658 fire and smoke, and 9,838 negative images with neither.
- Classes: smoke (0), fire (1)
- Acquisition: Download the public images-and-labels archive from the link in the D-Fire repository and store it in Google Drive for use in Colab. Keep the official train/test split (17,221 / 4,306 images) and set aside 10% of the training images for validation. A few short phone videos (e.g., candles, incense smoke, sunsets, red lights) will be recorded to demonstrate the video alarm.

## 5. Technical Approach
- Architecture sketch

```mermaid
flowchart LR
    A[Image / video frame] --> B[Resize to 640 x 640]
    B --> C[YOLOv8n detector]
    C --> D[Fire and smoke boxes + confidence]
    D --> E{Seen in 10 of last 15 frames?}
    E -- yes --> F[Fire alarm + snapshot]
    E -- no --> A
```

- Model: YOLOv8n (Ultralytics), fine-tuned from COCO-pretrained weights on D-Fire at 640 × 640 for up to 100 epochs with early stopping
- Framework: PyTorch (Ultralytics YOLOv8), OpenCV for video processing
- Hardware: Google Colab (T4 GPU)

## 6. Expected Challenges & Mitigations
- Challenge: False alarms from fire-like objects (sunsets, red lights, orange clothing, steam, fog)
- Solution: Train with D-Fire's 9,838 negative images and require detections to persist across frames before raising an alarm

- Challenge: Small or distant fires and thin smoke are hard to detect
- Solution: Train and run at 640 × 640 resolution and use augmentation (brightness changes, flips) to improve robustness

- Challenge: Long training time and Colab disconnections
- Solution: Use the lightweight YOLOv8n model, save checkpoints to Google Drive, and resume training if interrupted

- Challenge: Real fires cannot be safely staged for testing
- Solution: Evaluate on the D-Fire test set and use only small, supervised flames and smoke sources for the video demo
