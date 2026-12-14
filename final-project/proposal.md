# FireWatch: Real-Time Fire and Smoke Detection from CCTV Footage Using YOLO

*CSC173 Deep Computer Vision — Project Proposal*

| | |
|---|---|
| **Proponent** | Neil Anthony Balbutin |
| **Student No.** | 2023-0783 |

---

## I. Background and Motivation

The Bureau of Fire Protection recorded 18,256 fire incidents nationwide in 2024, and electrical fires remained the leading cause in early 2026. In densely built communities, markets, and school buildings, the first few minutes after ignition largely decide how much is lost.

Most buildings rely on smoke and heat detectors, which have three practical gaps:

1. They react only once smoke or heat physically reaches a ceiling sensor, which is slow in large or open spaces.
2. They do not work outdoors, such as in parking lots, open warehouses, or along streets.
3. They give responders no picture of where the fire is or how big it is.

Meanwhile, CCTV cameras are already installed in many barangays, schools, malls, and small businesses, yet their footage is seldom watched in real time. **FireWatch** aims to turn these existing cameras into an early-warning system. It detects fire and smoke directly in video and raises an alert with a snapshot, ideally before a conventional detector would trigger.

## II. Research Questions

- **RQ1.** How accurately can a lightweight, fine-tuned YOLO model localize fire and smoke in fixed-camera footage, compared with a classical color-rule detector?
- **RQ2.** How much does requiring detections to persist across consecutive frames reduce false alarms caused by fire-like objects (sunsets, red lights, orange clothing, steam, fog)?
- **RQ3.** Can the full pipeline run in real time (≥ 15 FPS) on modest hardware?

## III. Goals and Success Criteria

The figures below are **proposed targets**, not existing results. Final results will be reported as measured, together with sample counts.

| Goal | Metric | Target |
|---|---|---|
| Accurate frame-level detection | mAP@50 on held-out test set | ≥ 0.70 |
| | Per-class precision, recall, F1, mAP@50:95 | Reported |
| Reliable event-level alarms | Detection rate on fire/smoke clips | ≥ 90% |
| | False alarm rate on hard-negative clips | < 5% |
| | Time from first visible flame/smoke to alarm | < 5 s |
| Real-time operation | Inference speed on demo hardware | ≥ 15 FPS |

Two comparisons anchor the evaluation: (a) the learned detector versus an HSV color-and-motion baseline, and (b) temporal confirmation versus single-frame alarming, both run on identical clips.

## IV. Data

### Public data
The primary source is the [D-Fire dataset](https://github.com/gaiasd/DFireDataset) (Gaia Solutions on Demand). It contains 21,527 images annotated with YOLO-format bounding boxes:

- 1,164 fire only
- 5,867 smoke only
- 4,658 with both fire and smoke
- 9,838 with neither, many showing scenes easily mistaken for fire or smoke

The dataset's official split (17,221 train / 4,306 test) will be preserved, with a validation subset taken from the training portion.

### Local test clips
Because public footage is mostly from forests and foreign settings, a small set of local video clips will be recorded in Philippine indoor and outdoor scenes using a phone or webcam on a fixed mount. These clips are used **for testing only**, not for training.

- **Positives (about 20–30 clips):** candles, a lighter, and a small supervised cooking fire; smoke from incense or a smoke machine. No real structural fires will be staged, for safety reasons.
- **Hard negatives (about 20–30 clips):** sunsets, red/orange lights, LED signage, orange clothing, cooking steam, fog, dust, and headlights.
- **Privacy:** clips will be recorded in controlled settings and will not capture identifiable people without their consent.

### Preparation
Class IDs follow D-Fire's labels (*smoke* = 0, *fire* = 1). All images are resized to 640 × 640. Augmentation is applied to training data only: brightness/contrast jitter, blur, horizontal flips, and simulated CCTV noise and compression. Each local clip is labeled at the clip level (contains fire/smoke or not) with the time the fire or smoke first becomes visible, which is what the event-level metrics need. All exclusions and final counts will be documented.

## V. Proposed System

```mermaid
flowchart LR
    subgraph Input
        A[Camera or video file] --> B[OpenCV frame grab<br/>640 x 640]
    end
    subgraph Detection
        B --> C[YOLO fire/smoke detector]
        C --> D{Seen in K of<br/>last N frames?}
    end
    subgraph Response
        D -- yes --> E[Alert manager<br/>snapshot + clip + sound]
        E --> F[Telegram / email]
        E --> G[Streamlit dashboard]
    end
    D -- no --> B
    C --> G
```

**Detector.** YOLOv8n and YOLO11n (Ultralytics), initialized from COCO weights, will be fine-tuned on D-Fire for about 100 epochs with early stopping on validation mAP. Both are nano-sized, single-stage models meant for real-time use. For reference, a publicly released YOLOv8n fine-tuned on D-Fire reports roughly 0.754 mAP@50 on that dataset's test split. The model with the best balance of accuracy and speed will be deployed.

**Temporal confirmation.** Rather than alarming on any single frame, the system tracks a sliding window of the last *N* frames (starting at *N* = 15, about one second) and alarms only if fire or smoke appears above a confidence threshold in at least *K* of them (starting at *K* = 10). The threshold, *N*, and *K* are tuned on validation clips only. An optional rule requires smoke regions to grow or drift, which static haze does not.

**Alerting and interface.** A confirmed alarm saves a snapshot and short clip, plays a sound, and sends a message with the camera name and timestamp. A 60-second cooldown stops duplicate alerts. A Streamlit dashboard accepts a webcam, phone IP camera, RTSP stream, or video file and shows live boxes and alarm status.

**Baseline.** A hand-crafted HSV color and frame-difference detector provides the non-learned comparison point.

## VI. Evaluation Plan

1. **Frame level:** precision, recall, F1, mAP@50, and mAP@50:95 per class on the D-Fire test split.
2. **Event level:** the local fire/smoke clips and hard-negative clips, scored for detection rate, false alarm rate, and time to detect.
3. **Ablation:** the same clips with and without temporal confirmation, and the learned model versus the HSV baseline.
4. **Speed:** frames per second measured on the actual demo machine.

Controlled small flames cannot fully represent real structural fires. Public surveillance clips will be used for additional qualitative testing, and this limitation will be stated in the results.

## VII. Tools and Resources

- **Software:** Python, PyTorch, Ultralytics YOLO, OpenCV, scikit-learn, Streamlit
- **Annotation:** Roboflow or CVAT
- **Compute:** Google Colab or Kaggle GPU (T4 when available) for training; laptop CPU or entry-level GPU for live inference
- **Deliverables:** trained weights, evaluation notebook, local test clips, working dashboard, demo video

## VIII. Risks

- **Fire-look-alikes trigger false alarms.** *Response:* include D-Fire negatives and local hard negatives, use temporal confirmation, and tune thresholds on validation data.
- **Near-duplicate frames inflate test scores.** *Response:* keep D-Fire's official split and use local clips only for testing, never for training.
- **Domain gap between public data and Philippine scenes.** *Response:* test on local footage and report D-Fire and local results separately.
- **Real fires cannot be staged safely.** *Response:* use supervised small flames and smoke sources, add public footage for qualitative checks, and state the limitation.
- **Small, distant fires and thin smoke are hard to see.** *Response:* keep 640 × 640 input and break down results by object size.
- **Poor lighting at night.** *Response:* include dusk and indoor-lit footage, report results by lighting condition, and leave thermal cameras out of scope.
- **Limited compute.** *Response:* use nano models, train on Colab, and benchmark FPS on the real demo hardware.
