import torch
import os
import numpy as np
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

class SegmentationEngine:
    def __init__(self, model_cfg="configs/sam2.1/sam2.1_hiera_t.yaml", checkpoint="sam2.1_hiera_tiny.pt"):
        self.device = "cpu"
        self.predictor = None
        
        print(f"Loading SAM-2 Tiny: {checkpoint}...")
        
        # Try to resolve config path relative to the sam2 package
        import sam2
        package_root = os.path.dirname(sam2.__file__)
        possible_cfg_paths = [
            model_cfg,
            os.path.join("configs", model_cfg),
            model_cfg.replace(".yaml", ""),
            os.path.join("configs", model_cfg.replace(".yaml", ""))
        ]

        success = False
        for cfg in possible_cfg_paths:
            try:
                print(f"Trying SAM-2 config: {cfg}")
                self.model = build_sam2(cfg, checkpoint, device=self.device)
                self.predictor = SAM2ImagePredictor(self.model)
                print(f"SAM-2 loaded successfully with config: {cfg}")
                success = True
                break
            except Exception as e:
                last_error = e
                continue
        
        if not success:
            print(f"Error loading SAM-2: {last_error}")
            print(f"Checkpoint path: {checkpoint}")
            print("Tip: Ensure the checkpoint file exists in the current directory.")

    def set_image(self, image):
        """Prepares the image for SAM-2 processing."""
        if self.predictor is None:
            print("Error: SAM-2 Predictor not initialized. Skipping image processing.")
            return

        # image should be a PIL image or numpy array
        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))
        self.predictor.set_image(image)

    def predict_masks(self, boxes):
        """
        Predicts masks for a list of bounding boxes.
        boxes: List of [x1, y1, x2, y2]
        """
        if not boxes:
            return []
            
        input_boxes = np.array(boxes)
        # Using the batch box prediction capability
        masks, scores, logits = self.predictor.predict(
            box=input_boxes,
            multimask_output=False
        )
        
        # masks shape is (N, 1, H, W)
        return masks

if __name__ == "__main__":
    # Test stub
    pass
