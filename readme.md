# Face Detection, Tracking & Open-Set Recognition (OpenCV / Dlib)

A modular Python CLI application for **face detection**, **multi-object tracking**, **feature extraction**, and **open-set face recognition** in video streams using classical computer vision algorithms (Haar/LBP cascades, Dlib HOG+SVM, KCF/CSRT/TLD/MOSSE trackers, HOG descriptors, and k-NN with unknown rejection).

---

## Features

- **Face Detection**: Haar Cascades, LBP Cascades (OpenCV), Dlib Frontal Face Detector.
- **Hybrid Tracking**: Detection every *N* frames + KCF / CSRT / TLD / MOSSE trackers between detections (`DetectionBasedTracker`).
- **Feature Extraction**: HOG (`128×128` window, block `16×16`, stride `8×8`, cell `8×8`, 9 bins), histogram equalization, L2 normalization.
- **Open-Set Recognition**: k-NN with global mean-centering, Euclidean distance threshold, and ratio test (`best_dist / second_dist`) to reject unknown subjects as `"unknown"`.
- **Quality Evaluation**: IoU-based matching for detection/tracking (`TPR`, `FNR`, `FPR`, `FDR`) and open-set recognition metrics (`closed-set accuracy`, open-set `TP/FP/FN/TN`, `TPR/FNR/FPR/TNR`, `open-set accuracy`).
- **Video Utilities**: horizontal video stitching for multi-face test scenes, interactive ROI annotation, frame extraction.
- **Reproducible CLI**: `argparse`-based subcommands for the entire pipeline.

---

## Project Structure

```text
Face_recognition_project/
├── main.py                     # CLI entry point (subcommands)
├── requirements.txt
├── README.md
├── models/                     # Local Haar/LBP cascade XML files
│   ├── haarcascade_frontalface_alt2.xml
│   └── lbpcascade_frontalface_improved.xml
├── src/
│   ├── __init__.py
│   ├── io_utils.py             # VideoLoader
│   ├── video_stitcher.py       # VideoStitcher
│   ├── annotation.py           # FaceAnnotator
│   ├── feature_extraction.py   # FeatureExtractor
│   ├── face_detecting.py       # BaseFaceDetector, CascadeFaceDetector, DlibFaceDetector
│   ├── face_tracking.py        # BaseFaceTracker, OpenCVFaceTracker, DetectionBasedTracker
│   ├── recognition.py          # KNNFaceRecognizer
│   └── evaluation.py           # QualityEvaluator
├── data/
│   ├── train_data/             # Static images per subject (≥10 subjects × ≥10 photos)
│   │   └── descriptors/        # <id>_descriptors.txt (N × 8100)
│   ├── test_data/              # Test videos (≥20 known + ≥10 unknown, ≥100 frames each)
│   └── annotations.txt         # Manual face annotations
└── reports/                    # JSON metrics, processed videos, screenshots, report.pdf


Algorithm Pipeline

1. Convert input frame to grayscale.
2. Detect faces every 10 frames (Haar / LBP / Dlib) on a downscaled frame (detect_scale).
3. Filter false boxes by aspect ratio and minimum area.
4. Track detected faces on intermediate frames using KCF / CSRT / TLD / MOSSE; re-associate detections by IoU.
5. Crop face with margin, resize to 128×128, apply histogram equalization, compute HOG vector, L2-normalize.
6. k-NN recognition over centered/normalized descriptors:
   · reject as "unknown" if best_dist > threshold or best_dist / second_dist > ratio.
7. Aggregate detection/tracking and open-set recognition metrics.


Cascade Models

Ensure the XML files exist in models/:

· models/haarcascade_frontalface_alt2.xml
· models/lbpcascade_frontalface_improved.xml

They can be copied from opencv-custom/etc/... or site-packages/cv2/data/. For dlib detector, cascade files are not required.


Command             Description                                                     Example
guide               (instruction, help_APP) Show usage instructions                 python main.py guide
read                Print video stats and play video                                python main.py read -v data/test_data/36.173.mp4
stitch              Stitch two videos horizontally                                  python main.py stitch -v1 a.mp4 -v2 b.mp4 -o data/test_data/ab.stitched_video.mp4
annotate            Pick random frames and select face ROI with mouse               python main.py annotate -d data/test_data -o data/annotations.txt -n 10
save_photo          Save a specific frame as PNG                                    python main.py save_photo -v data/test_data/36.173.mp4 -f 10 -o data/train_data/36_frame_10.png
extract             Extract HOG descriptors per subject                             python main.py extract -d data/train_data -a data/annotations.txt -o data/train_data/descriptors -m hog
track               Detect + track faces                                            python main.py track -v data/test_data/36.173.mp4 -d haar -t kcf -i 10 -o reports/track.mp4
recognize           Detect + track + open-set recognize                             python main.py recognize -v data/test_data/36.173.mp4 -d dlib -t mosse -i 10 --threshold 1.25 --ratio 0.95 -o reports/rec.mp4
evaluate            Compute quality metrics on annotated videos                     python main.py evaluate --dir data/test_data -a data/annotations.txt -d dlib -t mosse -i 10 --threshold 1.25 --ratio 0.95 --iou 0.5 -nd -o reports/metrics_dlib_mosse.json

Common Options (track, recognize, evaluate)

· -d, --detector {haar,lbp,dlib} — detector type (default: haar)
· -c, --cascade <path> — custom cascade XML path
· -t, --tracker {kcf,csrt,tld,mosse} — tracker type (default: kcf)
· -i, --interval <int> — detection interval in frames (default: 10)
· --scale-factor, --min-neighbors, --min-size W H, --upsample, --no-equalize — detector hyperparameters
· -th, --threshold <float> — k-NN distance threshold
· -r, --ratio <float> — k-NN ratio threshold (best_dist / second_dist)
· -nd, --no-display — disable GUI window (headless mode)