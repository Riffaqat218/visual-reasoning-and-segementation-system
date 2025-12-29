import cv2
import numpy as np
from PIL import Image
import os
import sys
import argparse

# --- Path Setup ---
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
# Add the sam2_repo to sys.path so 'import sam2' works
sam2_repo_path = os.path.abspath(os.path.join(current_dir, "models", "sam2_repo"))
if os.path.exists(sam2_repo_path):
    sys.path.insert(0, sam2_repo_path)
# ------------------

from grounding_engine import GroundingEngine
from segmentation_engine import SegmentationEngine

def overlay_masks(image, masks, labels=None):
    """
    Overlays masks on the image with different colors.
    """
    image_np = np.array(image).copy()
    for i, mask in enumerate(masks):
        # mask is (1, H, W) or (H, W)
        if mask.ndim == 3:
            mask = mask[0]
            
        color = np.random.randint(0, 255, (3,)).tolist()
        
        # Create coloring mask
        colored_mask = np.zeros_like(image_np)
        colored_mask[mask > 0] = color
        
        # Blend
        image_np = cv2.addWeighted(image_np, 1.0, colored_mask, 0.5, 0)
        
    return image_np

def main(image_path, query, grounding_query, task):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return

    # Load image
    image = Image.open(image_path).convert("RGB")
    
    # Initialize engines
    # GroundingEngine now handles Moondream2 (Reasoning) and OWL-ViT (Grounding)
    grounding_engine = GroundingEngine()
    
    # 1. Reasoning: Description
    if task in ["describe", "all"]:
        print("Generating image description...")
        description = grounding_engine.get_description(image)
        print(f"\nDESCRIPTION:\n{description}\n")

    # 2. Reasoning: Question Answering
    if (task in ["ask", "all"]) and query:
        print(f"Asking question: '{query}'...")
        answer = grounding_engine.ask_question(image, query)
        print(f"\nANSWER:\n{answer}\n")

    # 3. Segmentation
    # Use grounding_query if provided, else fallback to query
    seg_target = grounding_query if grounding_query else query
    if task in ["segment", "all"] and seg_target:
        # Default segmentation workflow
        segmentation_engine = SegmentationEngine(
            model_cfg="sam2.1/sam2.1_hiera_t.yaml", 
            checkpoint="sam2.1_hiera_tiny.pt"
        )

        print(f"Finding objects for grounding: '{seg_target}'...")
        grounding_results = grounding_engine.get_grounding_boxes(image, seg_target)
    
        bboxes = grounding_results.get('bboxes', [])
        labels = grounding_results.get('labels', [])

        if bboxes:
            print(f"Found {len(bboxes)} objects. Creating masks...")
            segmentation_engine.set_image(image)
            masks = segmentation_engine.predict_masks(bboxes)

            # Result visualization
            result_image = overlay_masks(image, masks, labels)
            
            # Save output
            output_path = "result.png"
            cv2.imwrite(output_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
            print(f"Done! Result saved to {output_path}")
        else:
            print(f"No objects found for grounding query: '{seg_target}'. Skipping segmentation.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--query", type=str, default="", help="Question or general query")
    parser.add_argument("--grounding_query", type=str, default="", help="Specific object to segment (optional)")
    parser.add_argument("--task", type=str, choices=["segment", "describe", "ask", "all"], default="segment", help="Task: segment, describe, ask, or all")
    args = parser.parse_args()
    
    main(args.image, args.query, args.grounding_query, args.task)
