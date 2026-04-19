## 1. Summary
In embodied AI scenarios, pure segmentation and depth maps each have limitations for robot interaction. Combining both is crucial for effective 3D object perception.  
Furthermore, YOLOv10 eliminates the need for traditional Non-Maximum Suppression (NMS) by using a Consistent Dual Assignment strategy. This allows the model to automatically select optimal bounding boxes during training and directly output high-quality detections during inference.  
Grad-CAM generates attention heatmaps by analyzing gradients, highlighting the image regions that contribute most to the final classification and revealing where the model focuses its attention.

## 2. Algorithm Analysis
1. **SAM + Depth:** SAM provides precise object boundaries to correct the edge blur in depth maps, while the depth map supplies accurate spatial information.  
   
   * **Segmentation(SAM):** Explain the "Promptable" nature. Contrast Automatic Mask Generation vs. Point-based prompting.
   * **Depth Estimation(DPT):** 
      * Explain the transition from CNNs to Vision Transformers (ViT) for dense prediction. Providing depth information for monocular cameras.
      * Monocular depth estimation typically outputs relative depth. In practical applications, it is usually necessary to align this to real-world scale (in meters) using camera parameters or a known reference point.

2. **Object Detection(YOLOv10):** The key innovation of YOLOv10 is its Consistent Dual Assignment strategy, which eliminates the need for traditional Non-Maximum Suppression (NMS).  

    * **One-to-One Matching:** This branch is forced to generate only one optimal, high-quality bounding box per object, with the goal of pursuing the highest possible detection accuracy. 
    * **One-to-Many Matching:** The other branch is allowed to generate multiple prediction boxes per object, similar to traditional YOLO models. This provides richer supervisory signals and helps the model converge faster.
    * **Consistent Supervision:** The model is trained to ensure that the single optimal bounding box produced by the one-to-one branch is as consistent as possible with the highest-scoring bounding box from the one-to-many branch.

3. **Heatmap(Grad-CAM):** Gradient Class Activation Mapping
    1. **Select the Target Layer**: The last convolutional layer is typically chosen, as it contains the richest high-level semantic information used for the final decision.

    2. **Compute Gradients**: The model performs a forward pass to obtain the prediction score for the target class (e.g., "cup"). It then calculates the **gradients** of this score with respect to each spatial location in the selected feature layer. These gradients intuitively indicate: "**If I slightly change the value of this pixel, how much will the prediction score for 'cup' change?**" The larger the gradient, the more important that location is to the final decision.

    3. **Calculate Weights**: The gradients for each feature map are averaged to obtain the "importance weight" of that feature map for the "cup" decision.

    4. **Generate the Heatmap**: All feature maps are weighted and summed according to their respective importance weights. Feature maps that are highly relevant (such as "cup handle detector" or "circular rim detector") receive higher weights, while irrelevant ones receive lower weights. The resulting weighted sum highlights the regions in the original image that are strongly related to the cup, forming the attention heatmap.

## 3. Implementation
**Marmaid Flowchart:**  
* interactive_sam_depth
```bash
flowchart LR
    A[Load Image] --> B[Mouse Click on Object]
    B --> C[Real-time Mask Generation]
    C --> D[Fuse Depth Map]
    D --> E[Calculate Average Distance of the Object]

    style A fill:#e3f2fd,stroke:#1976d2
    style B fill:#e8f5e9,stroke:#388e3c
    style C fill:#fff3e0,stroke:#f57c00
    style D fill:#fce4ec,stroke:#c2185b
    style E fill:#f3e5f5,stroke:#7b1fa2
```

* patch_process
```bash
flowchart LR
    A[Load Image] --> B[Run Depth Estimation]
    B --> C[Save Depth Visualization]
    C --> D[Run SAM Segmentation]
    D --> E[Save SAM Visualization]

    style A fill:#e3f2fd,stroke:#1976d2
    style B fill:#e8f5e9,stroke:#388e3c
    style C fill:#fff3e0,stroke:#f57c00
    style D fill:#fce4ec,stroke:#c2185b
    style E fill:#f3e5f5,stroke:#7b1fa2
```

* fatch_heatmap
```bash
flowchart LR
    A[Load Configuration] --> B[Load Image]
    B --> C[Generate Heatmap]
    C --> D[Plot Image with Heatmap]
    D --> E[Display Reminder if YOLO Unavailable]

    style A fill:#e3f2fd,stroke:#1976d2
    style B fill:#e8f5e9,stroke:#388e3c
    style C fill:#fff3e0,stroke:#f57c00
    style D fill:#fce4ec,stroke:#c2185b
    style E fill:#f3e5f5,stroke:#7b1fa2
```

## 4. Results
![segment](/Sam_DepthEstimation/result_02_sam_seg.png) 

![depth estimate](/Sam_DepthEstimation/result_01_depth.png)

![object detect](/Detect_HeatMap/cup_detect_result.png)