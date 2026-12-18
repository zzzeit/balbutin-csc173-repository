# FireWatch: Real-Time Fire and Smoke Detection from CCTV Footage Using YOLOv8
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Neil Anthony Balbutin, 2023-0783  
**Semester:** AY 2026-2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)](https://pytorch.org) [![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-purple)](https://docs.ultralytics.com)

## Abstract
Fires in the Philippines are often detected late: the Bureau of Fire Protection recorded 18,256 fire incidents nationwide in 2024, and conventional smoke detectors react only when smoke reaches a ceiling sensor, do not work outdoors, and give responders no picture of the scene. Meanwhile, CCTV cameras are already common in barangays, schools, and businesses, but are rarely watched live. FireWatch turns that existing footage into an early warning system. A YOLOv8n object detector, initialized from COCO weights, was fine-tuned on the public D-Fire dataset (21,527 images, 2 classes: smoke and fire) for 100 epochs on a free Google Colab T4 GPU. On the 4,306-image held-out test set, the model reached **0.774 mAP@50** (target: 0.70), with 0.786 precision, 0.716 recall, and 117 FPS inference speed. Smoke was detected more reliably (0.835 AP@50) than fire (0.712 AP@50). To reduce false alarms from single-frame mistakes, detections pass through a temporal rule that raises an alarm only when fire or smoke appears in at least 10 of the last 15 frames. The project also contributes a live demo script that runs the detector and alarm on a webcam, a video file, a CCTV stream, the screen, or a single window, showing live bounding boxes, a Normal/Warning/ALARM status, and saving snapshots when an alarm fires.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
Fire is a frequent and deadly hazard in the Philippines, with 18,256 incidents recorded by the BFP in 2024 [1]. In dense communities, markets, and school buildings, the first few minutes after ignition largely decide how much is lost. Most buildings rely on smoke and heat detectors, which have three gaps: they are **slow** (they trigger only once smoke reaches the ceiling), **indoor only** (useless in parking lots, open markets, and streets), and **blind** (they give responders no view of where the fire is or how big it is). CCTV cameras, however, are already installed across barangays, schools, malls, and stores, yet most of that footage is never watched in real time. FireWatch uses computer vision to watch those feeds and raise an alert within seconds, with no new hardware.

### Objectives
- Fine-tune a YOLOv8n object detector to locate fire and smoke, targeting **≥ 0.70 mAP@50** on the held-out test set (achieved: **0.774**)
- Implement a complete pipeline: data preparation, training, validation, and test-set evaluation
- Apply the model to video with a temporal alarm rule (fire or smoke in ≥ 10 of the last 15 frames) and run it in real time on live sources

![Problem Demo](images/test_predictions.png)
*Model predictions on unseen D-Fire test images.*

## Related Work
- **YOLOv8 for real-time detection [2]:** single-stage, anchor-free detectors from Ultralytics; the nano variant (3.0M parameters) is designed for real-time use on modest hardware.
- **D-Fire dataset [3]:** a public fire and smoke dataset with YOLO-format boxes and many negative (no-fire) images; models trained on it are widely used as fire-detection baselines.
- **YOLO detectors on fire and smoke [4], [5]:** recent studies compare YOLO versions on open fire and smoke datasets and find that small (nano) models give a good balance of accuracy and speed for this task.
- **Gap:** most published work reports frame-level accuracy only. FireWatch adds a simple temporal alarm rule so the system makes an alarm decision over time, and packages it as a live tool for existing CCTV, aimed at Philippine settings.

## Methodology
### Dataset
- **Source:** [D-Fire dataset](https://github.com/gaiasd/DFireDataset) [3]: 21,527 images with 26,557 bounding boxes (11,865 smoke, 14,692 fire); 1,164 fire only, 5,867 smoke only, 4,658 fire and smoke, and 9,838 negative images with neither
- **Classes:** smoke (0), fire (1), confirmed by counting boxes per class before training
- **Split:** 72/8/20 train/val/test = 15,499 / 1,722 / 4,306 images. The official D-Fire test split was kept untouched; 10% of the training set was moved to validation with a fixed seed (42). An MD5 hash check found **0 duplicate images** across splits.
- **Preprocessing:** resizing to 640×640, pixel normalization to 0–1, augmentation (mosaic, horizontal flip, HSV brightness shifts, scaling and translation, light blur)

![Dataset Sample](images/dataset_sample.png)

### Architecture
```mermaid
flowchart LR
    A["Camera / video frame"] --> B["Resize to 640 × 640"]
    subgraph Y["YOLOv8n detector (3.0M parameters)"]
        direction LR
        C["Backbone<br/>CSPDarknet + C2f + SPPF"] --> D["Neck<br/>PAN-FPN, 3 scales"]
        D --> E["Head<br/>anchor-free, 2 classes"]
    end
    B --> C
    E --> F["Boxes + confidence<br/>smoke / fire"]
    F --> G{"Fire or smoke in ≥ 10<br/>of the last 15 frames?"}
    G -- yes --> H["ALARM<br/>+ snapshot saved"]
    G -- "no" --> I["Normal / Warning"]
    H --> J["Next frame"]
    I --> J
    J --> A
```
- **Backbone:** YOLOv8 CSPDarknet-style backbone with C2f blocks and SPPF, initialized from COCO-pretrained weights (transfer learning)
- **Neck:** PAN-FPN feature pyramid that combines features at three scales, which helps with both large flames and small, distant smoke
- **Head:** anchor-free, decoupled YOLOv8 detection head with 2 output classes (smoke, fire)
- **Model size:** 3.0M parameters (YOLOv8n)
- **Alarm logic:** a sliding window over the last N = 15 frames; an alarm fires only when fire or smoke (confidence ≥ 0.5) appears in at least K = 10 of them

![Alarm Rule](images/alarm_rule.png)

- **Hyperparameters:** Table below

| Parameter | Value |
|-----------|-------|
| Batch Size | 16 |
| Learning Rate | 0.01 (initial, linear decay) |
| Epochs | 100 (early-stopping patience 20) |
| Optimizer | SGD (auto-selected by Ultralytics) |
| Image Size | 640 × 640 |
| Pretrained Weights | yolov8n.pt (COCO) |
| Augmentation | `hsv_v=0.4`, `fliplr=0.5`, mosaic (default) |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 GPU (3.2 h total) |

### Training Code Snippet
```python
# FireWatch_training.ipynb excerpt
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(
    data='dfire.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    patience=20,
    seed=42,
    hsv_v=0.4, fliplr=0.5,
)

best = YOLO('runs/yolov8n_dfire/weights/best.pt')
metrics = best.val(data='dfire.yaml', split='test')
```

## Experiments & Results
### Metrics
| Split | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Inference Time (ms) |
|-------|---------|--------------|-----------|--------|---------------------|
| Validation (1,722 images) | 0.770 | 0.454 | 0.781 | 0.702 | — |
| **Test (4,306 images)** | **0.774** | **0.451** | **0.786** | **0.716** | **8.5** (117 FPS, T4) |

**Per-class results on the test set:**

| Class | Precision | Recall | F1 | AP@0.5 |
|-------|-----------|--------|----|--------|
| Smoke | 0.832 | 0.788 | 0.810 | 0.835 |
| Fire | 0.740 | 0.644 | 0.689 | 0.712 |

**Final training losses (epoch 100, box / cls / dfl):** train 1.091 / 0.645 / 1.109 · validation 1.264 / 0.916 / 1.155

![Training Curve](images/loss_curve.png)
![mAP Curve](images/map_curve.png)

Validation mAP@50 rose quickly in the first 30 epochs and levelled off near 0.77 after about epoch 60. Validation box and DFL losses were lowest around epochs 51–55 and then rose slightly, a sign of mild overfitting late in training; `best.pt` keeps the checkpoint with the best validation score.

![Confusion Matrix](images/confusion_matrix.png)

### Demo
[![FireWatch demo video](https://img.youtube.com/vi/QIqDXVssxUw/hqdefault.jpg)](https://youtu.be/QIqDXVssxUw?si=IO3kfjfzrYXFdnLN&t=326)

[Video: FireWatch presentation and live demo (YouTube)](https://youtu.be/QIqDXVssxUw?si=IO3kfjfzrYXFdnLN&t=326)

The demo runs `live_demo.py`, which draws live boxes and shows a **Normal / Warning / ALARM** status, saving a snapshot to `alarms/` when an alarm fires.

## Discussion
- **Strengths:** beats the 0.70 mAP@50 target with the smallest YOLOv8 model; very fast (117 FPS on a T4 GPU), fast enough for live video; smoke, often the earliest sign of a fire, is the strongest class (0.835 AP@50); the temporal rule stops one-frame false detections from becoming alarms.
- **Limitations:** fire recall is lower (0.644) than smoke (0.788), likely because of small or distant flames (still to be confirmed by reviewing missed detections); 61% of false detections on background are predicted as fire, likely bright or orange regions; the dataset contains few night or low-light scenes and was not collected in the Philippines; the model was evaluated on still images, not on long real CCTV recordings.
- **Insights:** most of the effort went into data handling, not modelling (getting the dataset into Colab, confirming class IDs, saving checkpoints against disconnects); counting boxes per class caught a possible label mix-up before training; validation mAP plateaued around epoch 60, so a shorter run would give nearly the same model.

## Ethical Considerations
- **Bias:** D-Fire is dominated by outdoor and wildfire-style scenes from outside the Philippines; indoor, nighttime, and local settings (markets, dense housing) are underrepresented, so performance there may be lower.
- **Privacy:** FireWatch is meant to run on CCTV that may show people. It detects only fire and smoke, stores nothing except alarm snapshots, and no faces or personal data were used to build it. Deployments should follow the Data Privacy Act of 2012 and inform people that cameras are in use.
- **Safety and over-reliance:** missed fires and false alarms are both possible. FireWatch is an early-warning aid and must not replace certified smoke detectors or fire safety procedures.
- **Misuse:** the same pipeline could be repurposed for broader surveillance; it should stay limited to fire and smoke detection.

## Conclusion
FireWatch fine-tuned YOLOv8n on the D-Fire dataset to detect fire and smoke at **0.774 mAP@50** on 4,306 unseen test images, above the 0.70 target, at 117 FPS. A 10-of-15-frames alarm rule turns per-frame detections into a stable alarm decision, and a live demo script runs the full system on a webcam, video, CCTV stream, screen, or a single window.

Future directions:
- Test and fine-tune on local Philippine CCTV footage, including night and indoor scenes
- Tune the confidence threshold and alarm rule to catch more small fires without raising false alarms
- Send alerts with snapshots to a phone (e.g., Telegram) and deploy on an edge device such as a Raspberry Pi or Jetson Nano

## Installation
1. Clone repo and open the project folder:
   ```bash
   git clone https://github.com/zzzeit/balbutin-csc173-repository.git
   cd balbutin-csc173-repository/final-project
   ```
2. Install deps: `pip install -r requirements.txt`
3. Download weights: the trained model is `models/best.pt` in this repository
4. Run the live demo:
   ```bash
   python live_demo.py --model models/best.pt                                  # webcam
   python live_demo.py --model models/best.pt --source video.mp4               # video file
   python live_demo.py --model models/best.pt --source screen                  # whole screen
   python live_demo.py --model models/best.pt --window "YouTube"               # one window (Windows)
   ```
   Close it with the window's X, Q, or Esc. Alarm snapshots are saved in `alarms/`.
5. To retrain: open `FireWatch_training.ipynb` in Google Colab with a T4 GPU and run the cells in order.

**requirements.txt:**
```
torch>=2.0
ultralytics
opencv-python
mss
numpy
```

## References
[1] Manila Bulletin, "BFP: Nationwide 2024 fire incidents up by 1,823 from previous year," Jan. 2025. https://mb.com.ph/2025/1/5/bfp-nationwide-2024-fire-incidents-up-by-1-823-from-previous-year  
[2] Jocher, G., et al. "YOLOv8," Ultralytics, 2023. https://docs.ultralytics.com  
[3] de Venâncio, P. V. A. B., et al. "D-Fire: an image data set for fire and smoke detection," Gaia Solutions on Demand. https://github.com/gaiasd/DFireDataset  
[4] Catargiu, C., Cleju, N., and Ciocoiu, I. B. "A Comparative Performance Evaluation of YOLO-Type Detectors on a New Open Fire and Smoke Dataset," *Sensors*, 2024. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11398105/  
[5] "Evaluating YOLOv9, YOLOv10 and YOLOv11 for smoke and fire detection," *Fire* (MDPI), 2025. https://www.mdpi.com/2571-6255/8/1/26

## GitHub Pages
View this project site: [https://zzzeit.github.io/balbutin-csc173-repository/final-project/](https://zzzeit.github.io/balbutin-csc173-repository/final-project/)
