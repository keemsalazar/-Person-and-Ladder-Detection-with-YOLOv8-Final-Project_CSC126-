# Person and Ladder Detection Using YOLOv8s
CSC 126 - Graphics and Visual Computing, Final Project
Caraga State University - College of Computing and Information Sciences
## Group Members

- Morgadez, Eunice A.
- Salazar, Kimberlee Kate V.

## Project Overview

This project trains a YOLOv8 object detection model that locates **people** and **ladders** in images and video, a safety-related use case for construction and workplace monitoring. The model draws a bounding box around each detection and shows its class and confidence score.

The Colab notebook covers dataset preparation, model training, evaluation on the validation set, and inference on new video captured by the group.

## Dataset

- **Name:** People and Ladders (Roboflow Universe, by Roboflow Universe Projects)
- **Link:** https://universe.roboflow.com/roboflow-universe-projects/people-and-ladders
- **License:** CC BY 4.0
- **Classes (2):** Ladder, Person
- **Original size:** 974 images with bounding box annotations

| Split | Original images | Images used for training |
|---|---|---|
| Train | 682 | 2,046 (after 3x augmentation) |
| Validation | 195 | 195 |
| Test | 97 | 97 |

**Preprocessing (Roboflow):** Auto-Orient and Resize to 640 x 640 (Stretch). Resizing gives YOLOv8 a consistent input size, and Auto-Orient fixes images saved with rotated EXIF data.

**Augmentation (training split only):** Horizontal flip, rotation between -10 and +10 degrees, and brightness between -20% and +20%, producing 3 outputs per training image. These changes simulate people and ladders on either side of the frame, slightly tilted cameras, and different lighting.

The dataset was exported in YOLOv8 format (`train/`, `valid/`, `test/`, each with `images/` and `labels/`, plus `data.yaml`).

<img width="1917" height="1022" alt="image" src="https://github.com/user-attachments/assets/239113d0-b395-495e-9b1a-0b13e0b49eb5" />

## Model Training

- **Model:** YOLOv8s, fine-tuned from COCO-pretrained `yolov8s.pt`. It balances speed and accuracy, fits on the free Colab T4 GPU, and is fast enough for real-time use.
- **Settings:** 30 epochs, image size 640, batch size 16, default Ultralytics optimizer (auto-selected AdamW)
- **Hardware:** Google Colab, Tesla T4 GPU. Training took about 15 minutes (0.243 hours).
- **Weights:** `best.pt` (best checkpoint)

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(data="data.yaml", epochs=30, imgsz=640, batch=16)
```

## Evaluation Results (validation set, 195 images, 479 instances)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **All** | 0.965 | 0.922 | 0.960 | 0.811 |
| Ladder | 0.968 | 0.931 | 0.970 | 0.842 |
| Person | 0.962 | 0.913 | 0.950 | 0.781 |

**Inference speed per image:** 1.7 ms preprocess, 10.3 ms inference, 1.2 ms postprocess (Tesla T4).

## Testing on New Video

The final weights (`best.pt`) were tested on a **new video captured by the group** (not part of the dataset), using a confidence threshold of 0.4.

| Item | Result |
|---|---|
| Test video | |
| Frames processed | 118 |
| Person detections | |
| Ladder detections | |
| Average confidence | |
| Inference time | about 9-21 ms per frame |

**Observations:**

**Limitations:**

## How to Run the Notebook

1. Download the notebook (`CSC126_Final_Project_YOLOv8_People_and_Ladders_Image_Dataset.ipynb`) from this repository and open it in [Google Colab](https://colab.research.google.com).
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Create a free Roboflow account, fork the dataset, and replace `YOUR_API_KEY` in Section 2 with your own API key.
4. Run the cells from top to bottom. To test your own video, upload it in Section 8.

To use the trained model directly:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict("your_video.mp4", conf=0.4, save=True)
```

## Credits

- Dataset: *People and Ladders* by Roboflow Universe Projects, CC BY 4.0
- Model and training framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Dataset tools: [Roboflow](https://roboflow.com)

