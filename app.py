import gradio as gr
import cv2
import numpy as np
from PIL import Image
import os
import sys

# --- Path Setup ---
# Add the sam2_repo to sys.path so 'import sam2' works
current_dir = os.path.dirname(os.path.abspath(__file__))
sam2_repo_path = os.path.abspath(os.path.join(current_dir, "models", "sam2_repo"))
if os.path.exists(sam2_repo_path):
    sys.path.insert(0, sam2_repo_path)
# ------------------

from grounding_engine import GroundingEngine
from segmentation_engine import SegmentationEngine

# --- Model Initialization (Global) ---
print("Initializing Engines... This may take a moment.")
grounding_engine = GroundingEngine()
segmentation_engine = SegmentationEngine(
    model_cfg="sam2.1/sam2.1_hiera_t.yaml", 
    checkpoint="sam2.1_hiera_tiny.pt"
)
print("Engines Ready.")

def overlay_masks(image, masks):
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

def process_image(image, user_question, grounding_query):
    if image is None:
        return None, "Please upload an image."

    results_text = []
    output_image = image

    # 1. Reasoning: Question Answering (if provided)
    if user_question:
        try:
            print(f"Asking: {user_question}")
            answer = grounding_engine.ask_question(image, user_question)
            results_text.append(f"**Q:** {user_question}\n**A:** {answer}")
        except Exception as e:
            results_text.append(f"**Error (VQA):** {str(e)}")

    # 2. Grounding & Segmentation (if provided)
    if grounding_query:
        try:
            print(f"Grounding: {grounding_query}")
            # First, find boxes
            grounding_results = grounding_engine.get_grounding_boxes(image, grounding_query)
            bboxes = grounding_results.get('bboxes', [])
            
            if bboxes:
                results_text.append(f"**Grounding:** Found {len(bboxes)} matches for '{grounding_query}'.")
                
                # Second, segment
                segmentation_engine.set_image(image)
                masks = segmentation_engine.predict_masks(bboxes)
                
                # Draw masks
                output_image = overlay_masks(image, masks)
            else:
                results_text.append(f"**Grounding:** No matches found for '{grounding_query}'.")

        except Exception as e:
            results_text.append(f"**Error (Segmentation):** {str(e)}")

    # Fallback if no specific task
    if not user_question and not grounding_query:
        # Just generate a description
        try:
            print("Generating description...")
            desc = grounding_engine.get_description(image)
            results_text.append(f"**Description:** {desc}")
        except Exception as e:
             results_text.append(f"**Error (Description):** {str(e)}")

    return output_image, "\n\n".join(results_text)


# --- Gradio UI Layout ---
with gr.Blocks(title="Visual Reasoning & Segmentation") as demo:
    gr.Markdown("# 👁️ Visual Reasoning & Segmentation (CPU)")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Input Image")
            user_question = gr.Textbox(label="Ask a Question (VQA)", placeholder="e.g., How many flowers?")
            grounding_query = gr.Textbox(label="Object to Detect (Segmentation)", placeholder="e.g., rose, leaves")
            run_btn = gr.Button("Run Analysis", variant="primary")
        
        with gr.Column():
            output_image = gr.Image(type="numpy", label="Result with Masks")
            output_text = gr.Markdown(label="Answers & Info")

    run_btn.click(
        fn=process_image,
        inputs=[input_image, user_question, grounding_query],
        outputs=[output_image, output_text]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
