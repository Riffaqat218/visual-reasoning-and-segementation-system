# Grounded Visual Reasoning & Segmentation (CPU-Optimized)

## Introduction
This project is a comprehensive AI pipeline designed to run on **consumer-grade CPUs (Windows/macOS/Linux)**. It combines state-of-the-art vision models to perform three distinct tasks in a single pass:
1.  **Visual Reasoning**: Generating detailed natural language descriptions of an image.
2.  **Visual Question Answering (VQA)**: Answering specific questions about the image content.
3.  **Grounded Segmentation**: Finding specific objects based on a text query and creating pixel-perfect transparency masks.

Unlike many modern AI systems that require expensive NVIDIA GPUs, this pipeline is specifically tuned for CPU execution using lightweight, high-efficiency models.

---

## 🏗️ Architecture Structure
The system follows a **Hybrid Model Strategy**, using the best model for each specific sub-task to maximize performance on CPU:

| Component | model | Role | Why? |
| :--- | :--- | :--- | :--- |
| **Reasoning Engine** | **Moondream2** (1.6B) | Description & VQA | Tiny, smart, and doesn't require complex GPU libraries like `flash-attn`. |
| **Grounding Engine** | **OWL-ViT** (Base) | Object Detection | Rapidly identifies bounding boxes for text-based queries. |
| **Segmentation Engine** | **SAM-2.1 Tiny** | Pixel Masking | Provides industry-leading segmentation accuracy with minimal CPU overhead. |

### The Workflow
1.  **Load Models**: Engines are initialized in a memory-efficient way (`low_cpu_mem_usage`).
2.  **Analyze**: Moondream2 "reads" the image to provide descriptions and answers questions.
3.  **Ground**: OWL-ViT takes a `grounding_query` and finds the coordinates of specified objects.
4.  **Segment**: SAM-2 takes those coordinates and generates a binary mask, which is then overlaid on the original image.

---

## 📚 Libraries & Dependencies
The project relies on the following key libraries:
*   `torch`: The core deep learning framework.
*   `transformers` & `tokenizers`: For loading and running Moondream2 and OWL-ViT.
*   `sam2`: For the Segment Anything Model 2.1 logic.
*   `opencv-python` (cv2): For image processing and mask overlay.
*   `Pillow`: For image loading and manipulation.
*   `einops` & `timm`: Support libraries for modern vision architectures.

---

## 🚀 Usage Example

### Command:
```powershell
python main.py --image "plants.jpg" --task all --query "How many flowers are there?" --grounding_query "rose"
```

### Expected Output:
```text
Loading OWL-ViT: google/owlvit-base-patch32...
Loading Moondream2: vikhyatk/moondream2...
Engines loaded successfully.

GENERATING IMAGE DESCRIPTION...
"A single, vibrant red rose in full bloom is the focal point of the image. The rose is surrounded by dark green leaves..."

ASKING QUESTION: 'How many flowers are there?'...
ANSWER: "There are two flowers visible in the image."

FINDING OBJECTS FOR GROUNDING: 'rose'...
OWL-ViT found 2 matches for 'rose'

Done! Result saved to result.png
```

### Result Visualization
The system produces a file named `result.png` where the detected objects (the "rose") are highlighted with a semi-transparent colored mask.

---

## 🛠️ Technical Notes (Windows/CPU)
*   **Memory Management**: Uses `low_cpu_mem_usage=True` to prevent system crashes during model loading.
*   **No GPU Needed**: Avoids `flash-attn` dependencies, making it compatible with anyone running a standard Windows environment.
*   **Download Phase**: On the first run, the system will download approximately 4-6GB of model weights to your local HuggingFace cache.
