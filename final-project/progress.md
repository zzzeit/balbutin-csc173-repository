# CSC173 Deep Computer Vision Project Progress Report
**Student:** Neil Anthony Balbutin, 2023-0783  
**Date:** Dec. 16, 2026  
**Repository:** [https://github.com/zzzeit/balbutin-csc173-repository.git](https://github.com/zzzeit/balbutin-csc173-repository.git)  

**Project:** FireWatch: Real-Time Fire and Smoke Detection from CCTV Footage Using YOLOv8


## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 21,527 D-Fire images downloaded, split, and verified (0 duplicates across splits) |
| Initial Training | ✅ Completed | 100 / 100 epochs completed in 3.2 hours on a Tesla T4 |
| Test Set Evaluation | ✅ Completed | mAP@50 = 0.774 on 4,306 held-out test images (target: ≥ 0.70) |
| Fire Alarm on Video | ⏳ In Progress | 10-of-15-frames alarm implemented; live screen/webcam demo script working, demo video not yet recorded |

## 1. Dataset Progress
- **Total images:** 21,527 (D-Fire dataset): 1,164 fire only, 5,867 smoke only, 4,658 fire and smoke, 9,838 with neither (negatives)
- **Train/Val/Test split:** 72% / 8% / 20%, or 15,499 / 1,722 / 4,306 images (official D-Fire test split kept; 10% of the training set moved to validation with a fixed seed)
- **Classes implemented:** 2 classes: smoke (0), fire (1), with 26,557 bounding boxes in total (11,865 smoke, 14,692 fire)
- **Preprocessing applied:** Resize(640), pixel normalization to 0–1, augmentation (mosaic, horizontal flip, brightness/HSV shifts, scaling and translation, light blur)

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

## 2. Training Progress

**Training Curves (so far)**
![Loss Curve](images/loss_curve.png)
![mAP Curve](images/map_curve.png)

Validation mAP@50 rose quickly in the first 30 epochs and levelled off at about 0.77 after epoch 60, while training loss kept falling. Validation box and DFL losses stopped improving around epoch 50, which suggests the model was close to its best before the 100 epochs ended.

**Current Metrics:**
| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Loss (box / cls / dfl) | 1.091 / 0.645 / 1.109 | 1.264 / 0.916 / 1.155 | — |
| mAP@0.5 | — | 0.770 | 0.774 |
| mAP@0.5:0.95 | — | 0.454 | 0.451 |
| Precision | — | 0.781 | 0.786 |
| Recall | — | 0.702 | 0.716 |

*YOLOv8 computes mAP, precision, and recall only on held-out data, so the Train column lists losses only. Final model: `best.pt` (YOLOv8n, 3.0M parameters).*

**Per-class results on the test set:**
| Class | Precision | Recall | F1 | mAP@0.5 |
|-------|-----------|--------|----|---------|
| Smoke | 0.832 | 0.788 | 0.810 | 0.835 |
| Fire | 0.740 | 0.644 | 0.689 | 0.712 |

![Confusion Matrix](images/confusion_matrix.png)

**Sample test predictions:**
![Test Predictions](images/test_predictions.png)

**Speed:** 117 FPS on a Tesla T4 (single image, 640 × 640), well above the 15 FPS needed for real time.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Dataset link is on OneDrive and blocked direct download in Colab | ✅ Fixed | Uploaded the zip once to Google Drive; the notebook now copies it into Colab in minutes |
| Notebook could not find the train/test folders | ✅ Fixed | Folder search now finds images and labels by content instead of exact names |
| Unsure which class ID is fire and which is smoke | ✅ Fixed | Counted boxes per class (fire has more boxes, 14,692 vs 11,865) to confirm smoke = 0, fire = 1 |
| Long training time and risk of Colab disconnecting | ✅ Fixed | Saved all checkpoints to Google Drive so training can resume from `last.pt` |
| Lower recall on fire (0.644) than smoke (0.788) | ⏳ Ongoing | Likely cause: small or distant flames (to be confirmed by reviewing missed detections); will test a lower confidence threshold for the alarm |
| False positives on background (e.g., bright or orange regions) | ⏳ Ongoing | The 10-of-15-frames alarm rule filters out one-frame mistakes; to be checked in the video demo |

## 4. Next Steps (Before Final Submission)
- [x] Complete training (100 epochs)
- [x] Evaluate on the held-out test set
- [ ] Run the fire alarm on sample fire and no-fire videos and save the labeled output
- [ ] Tune the alarm's confidence threshold to improve fire recall
- [ ] Record 5-min demo video (live screen detection with the alarm)
- [ ] Write complete README.md with results
