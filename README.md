# Hello-Computer-Vision

This directory contains a suite of computer vision tools and algorithms focused on object detection, spatial heatmaps, segmentation, and depth estimation. These modules are optimized for the **phmr_pt2.4** conda environment.

## 🛠 Installation & Setup

Follow these steps to set up the `phmr_pt2.4` environment and download the necessary model weights.

### 1. Environment Creation
If you haven't created the environment yet, use the following commands:
```bash
# Create a new conda environment with Python 3.11
conda create -n phmr_pt2.4 python=3.11 -y
conda activate phmr_pt2.4

# Install PyTorch with CUDA 12.8 support (adjust according to your hardware)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

### 2. Install Dependencies
Install the required computer vision and utility libraries:
```bash
# Core CV Libraries
pip install ultralytics opencv-python segment-anything transformers

# Utilities & Visualization
pip install numpy pillow matplotlib tqdm
```

### 3. Download Model Weights
- **SAM (Segment Anything):**
  Download the ViT-H weights and place them in the project root:
  ```bash
  wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
  ```
- **YOLOv10:**
  The `ultralytics` library will automatically download `yolov10x.pt` on the first run.

---

## 🚀 Algorithms & Models

### 1. Object Detection & Heatmap Generation
- **Model:** **YOLOv10x** (via `ultralytics`)
- **Functionality:** 
    - Real-time object detection (e.g., detecting a 'cup').
    - **Heatmap Extraction:** Generates spatial heatmaps by projecting detection boxes onto a 2D plane, applying confidence-weighted filling, and using **Gaussian Smoothing** (OpenCV) to create intensity gradients.
    - **Fallback:** Includes a simulated heatmap generator using 2D Gaussian distributions for testing when models are unavailable.
- **Key Script:** `Detect_HeatMap/fatch_heatmap.py`

### 2. Segment Anything (SAM)
- **Model:** **SAM ViT-H** (`sam_vit_h_4b8939.pth`)
- **Functionality:**
    - **Interactive Segmentation:** Supports point-based prompts (left-click for foreground, right-click for background) to isolate specific objects.
    - **Automatic Mask Generation:** Capable of full-image "everything" segmentation.
- **Key Scripts:** `Sam_DepthEstimation/interactive_sam_depth.py`, `Sam_DepthEstimation/patch_process.py`

### 3. Depth Estimation
- **Model:** **DPT-Large** (Dense Prediction Transformer via `Intel/dpt-large`)
- **Functionality:** 
    - Provides relative depth maps from single RGB images.
    - Integrated with SAM to provide depth statistics (e.g., mean depth) for specific segmented objects.
- **Key Scripts:** `Sam_DepthEstimation/interactive_sam_depth.py`, `Sam_DepthEstimation/patch_process.py`

---

## 🛠 Environment Configuration (`phmr_pt2.4`)

The modules are tested and deployed in the `phmr_pt2.4` environment. Key dependencies include:

| Category | Library | Version |
| :--- | :--- | :--- |
| **Deep Learning** | `torch` | 2.12.0.dev (CUDA 12.8) |
| | `torchvision` | 0.27.0.dev |
| | `transformers` | Latest (DPT support) |
| **CV Models** | `ultralytics` | 8.3.80 (YOLOv8/v9/v10) |
| | `segment-anything` | 1.0 |
| **Processing** | `opencv-python`| 4.13.0 |
| | `numpy` | 2.4.4 |
| | `pillow` | 12.2.0 |
| **Visualization**| `matplotlib` | 3.10.8 |

### Usage Notes
- **SAM Weights:** Ensure `sam_vit_h_4b8939.pth` is present in the root or specified path.
- **Device:** Scripts automatically detect and utilize **CUDA** if available for GPU acceleration.
- **Interactivity:** The `interactive_sam_depth.py` script provides a GUI for real-time segmentation and depth analysis.

## 🧠 Knowledge & Insights
For a deep dive into the theoretical background of the algorithms used here (e.g., Sam and depth estimation, Object Detection and Heatmap math), see [KNOWLEDGE.md](./KNOWLEDGE.md).
