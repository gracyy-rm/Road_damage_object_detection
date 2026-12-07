# Road Damage Detection

A comparative object detection project for identifying and localizing road surface damage using YOLOv8 and RT-DETR architectures. This project focuses on model training, custom inference development, independent evaluation, and quantitative performance analysis.

---

## 1. Overview

### Problem Statement

Road damage, including cracks, potholes, and surface deterioration, is a major challenge for road infrastructure maintenance and public safety.

Traditional road inspection relies heavily on manual assessment, which can be time-consuming, resource-intensive, and difficult to scale across large road networks.

This project explores automated road damage detection using deep learning-based object detection models to identify and localize different categories of road damage from images.

### Project Pipeline

The project follows a complete object detection workflow:

1. Dataset exploration and preparation.
2. Training three object detection architectures.
3. Developing a custom inference pipeline.
4. Evaluating predictions using an independently implemented evaluation pipeline.
5. Performing quantitative and qualitative error analysis.
6. Comparing model performance and selecting the preferred architecture.

### Models Trained

| Architecture | Model |
|---|---|
| YOLOv8 | YOLOv8-Small |
| YOLOv8 | YOLOv8-Large |
| RT-DETR | RT-DETR-Large |

### Implementation

- **Training:** Model training using Ultralytics.
- **Inference:** Custom inference pipeline supporting all three trained architectures.
- **Evaluation:** Custom evaluation implementation integrated into my computer vision library.
- **Analysis:** Dataset-level and class-level performance analysis.

### Project Resources

| Resource | Location |
|---|---|
| Training notebook | [`notebooks/yolo-training.ipynb`](./notebooks/yolo-training.ipynb) |
| Source code and evaluation library | [`src/`](./src/) |
| Evaluation notebooks | [`notebooks/`](./notebooks/) |
| Dataset analysis graphs | [`graphs/`](./graphs/) |
| YOLOv8-L error analysis | [`YOLOV8L_EVALUATION_AND_ERROR_ANALYSIS.md`](./YOLOV8L_EVALUATION_AND_ERROR_ANALYSIS.md) |

---

## 2. Dataset

### Dataset Overview

This project uses the **Road Damage Detection 2022 (RDD2022)** dataset.

The dataset contains road images collected across different geographical environments, providing diverse road conditions and damage patterns for object detection.

<img width="403" height="105" alt="image" src="https://github.com/user-attachments/assets/6f64b4c5-6ecf-474c-96ed-4fa82959be89" />


### Target Classes

The detection task consists of five road damage categories:

| Class ID | Damage Category | Description |
|---|---|---|
| 0 | Longitudinal Crack | Cracks running parallel to the road direction |
| 1 | Transverse Crack | Cracks running across the road direction |
| 2 | Alligator Crack | Interconnected cracks forming a pattern resembling alligator skin |
| 3 | Other Corruption | Other visible road surface deterioration |
| 4 | Pothole | Depressions or cavities in the road surface |

### Class Distribution

The dataset contains 65,712 annotated objects across five classes.

<img width="566" height="123" alt="image" src="https://github.com/user-attachments/assets/7c72ee05-f592-4445-9724-d80224aaf4c8" />


### Dataset Visualizations

**Object Distribution by Class**

This visualization highlights the distribution of annotated road damage categories and potential class imbalance.

![Object Distribution](./graphs/object_dist_by_class.png)

## 3. Model Comparison

Three object detection architectures were trained and evaluated using a common evaluation pipeline.

### Evaluation Methodology

Rather than relying exclusively on framework-reported validation metrics, I implemented an independent evaluation pipeline to assess model predictions consistently.
Model evaluation was performed using a custom evaluation pipeline built with my computer vision library, [cv-toolkit](https://github.com/gracyy-rm/cv-toolkit).

The evaluation pipeline supports configurable bounding-box matching using either Intersection over Union (IoU) or Intersection over Smaller area (IoS). For this project, IoS was selected as the matching metric due to the considerable variation in bounding-box sizes across road damage annotations and predictions.

The evaluation process includes:

- Generating predictions using the custom inference pipeline.
- Applying confidence thresholds for prediction filtering.
- Matching predicted bounding boxes with ground-truth annotations.
- Identifying True Positives (TP), False Positives (FP), and False Negatives (FN).
- Calculating dataset-level and class-level evaluation metrics.


### Overall Dataset Evaluation

Each model is shown at the confidence threshold that gave its best F1 (tested from 0.1 to 0.9). Results are on 5,758 test images with 9,675 labelled objects, using IoS@0.5 matching.

| Model | Confidence | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8-S | 0.2 | 0.702 | 0.700 | 0.701 | 0.692 | 0.623 |
| YOLOv8-L | 0.2 | 0.699 | 0.708 | 0.703 | 0.696 | 0.630 |
| **RT-DETR-L** | 0.5 | **0.738** | 0.702 | **0.720** | **0.759** | **0.684** |

These scores use IoS-based matching, so they are not directly comparable with IoU-based benchmarks. Confidence thresholds were chosen on the same test images.

---

## 4. Results Summary

### Model Selection

**RT-DETR-L performed best** and is the preferred model. It has the highest F1, precision and mAP, with recall close to YOLOv8-L.

The confidence threshold matters: RT-DETR-L scores 0.688 F1 at 0.4 and 0.720 at 0.5.

### Class-wise F1

| Class | YOLOv8-S | YOLOv8-L | RT-DETR-L |
|---|---:|---:|---:|
| Longitudinal Crack | 0.683 | 0.690 | **0.712** |
| Transverse Crack | 0.667 | 0.667 | **0.685** |
| Alligator Crack | **0.760** | 0.753 | 0.759 |
| Other Corruption | 0.753 | 0.748 | **0.770** |
| Pothole | 0.635 | **0.658** | 0.651 |

### Comparative Observations

- **RT-DETR-L:** Best overall, leading on longitudinal cracks, transverse cracks and other corruption.
- **YOLOv8-L:** Slightly ahead on potholes.
- **YOLOv8-S:** Close to YOLOv8-L overall despite being much smaller.
- **Potholes** are the hardest class for all three models.

For error analysis with visual examples, see the [YOLOv8-L report](./YOLOV8L_EVALUATION_AND_ERROR_ANALYSIS.md).

---

## Repository Structure

```text
Road_damage_object_detection/
│
├── assets/
│   ├── Pothole_low_recall_fn.png
│   ├── YOLO_l_bestcases.png
│   ├── annotation_inconsistencies.png
│   └── high_fp_model_over_pred.png
│
├── graphs/
│   ├── object_dist_by_class.png
│   └── spatial_heatmap.png
│
├── notebooks/
│   └── Training and evaluation notebooks
│
├── src/
│   └── Custom inference pipeline
│
├── README.md
├── YOLOV8L_EVALUATION_AND_ERROR_ANALYSIS.md
└── requirements.txt
```

**Key directories:**
- `assets/` – Visual examples of model predictions, false negatives, false positives, and annotation inconsistencies.
- `graphs/` – Dataset distribution and analysis visualizations.
- `notebooks/` – Model training and experimentation notebooks.
- `src/` – Custom inference and evaluation pipeline implementation.

**External Dependency**
- [cv-toolkit](https://github.com/gracyy-rm/cv-toolkit) – Custom computer vision library used for the evaluation pipeline and object detection metric calculations.


## 6. YOLOv8-L: Evaluation and Error Analysis

The detailed error analysis was carried out on YOLOv8-L. It covers quantitative evaluation, class-wise performance, successful detections, false positives, false negatives, and dataset annotation inconsistencies.

**[Read YOLOv8-L Evaluation and Error Analysis](./YOLOV8L_EVALUATION_AND_ERROR_ANALYSIS.md)**
---

## 7. Future Scope and Improvements

Potential improvements to the current system include:

- **Annotation Refinement:** Investigating ambiguous and inconsistent bounding box annotations.
- **Hard Negative Mining:** Improving robustness against environmental patterns that generate false-positive detections.
- **Test-Time Augmentation:** Exploring augmentation strategies to improve the detection of smaller road damage instances.
- **Model Optimization:** Exploring model compression and inference optimization for resource-constrained deployment.
- **Dataset Generalization:** Evaluating performance on additional road damage datasets and unseen environmental conditions.

---

## 8. Quick Start

### Clone the Repository

```bash
git clone https://github.com/gracyy-rm/Road_damage_object_detection.git

cd Road_damage_object_detection
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

### Explore the Project

Start with the training and evaluation notebooks to understand the experimental workflow.

```text
notebooks/
```

**Note:** Dataset files and trained model checkpoints may need to be downloaded separately. Refer to the notebook configurations and project documentation for their locations.

---

## Acknowledgements

This project uses the Road Damage Detection 2022 dataset for road damage detection research and experimentation.

