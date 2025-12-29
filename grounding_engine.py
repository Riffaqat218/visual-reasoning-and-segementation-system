import torch
from transformers import OwlViTProcessor, OwlViTForObjectDetection, AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import numpy as np

class GroundingEngine:
    def __init__(self, owlvit_id="google/owlvit-base-patch32", moondream_id="vikhyatk/moondream2"):
        self.device = "cpu"
        
        # 1. Load OWL-ViT for Grounding/Detection
        print(f"Loading OWL-ViT: {owlvit_id}...")
        self.owl_processor = OwlViTProcessor.from_pretrained(owlvit_id)
        self.owl_model = OwlViTForObjectDetection.from_pretrained(owlvit_id).to(self.device)
        self.owl_model.eval()
        
        # 2. Load Moondream2 for Reasoning/QA
        print(f"Loading Moondream2: {moondream_id}...")
        self.md_tokenizer = AutoTokenizer.from_pretrained(moondream_id)
        self.md_model = AutoModelForCausalLM.from_pretrained(
            moondream_id, 
            trust_remote_code=True,
            low_cpu_mem_usage=True
        ).to(self.device)
        self.md_model.eval()
        
        print("Engines loaded successfully.")

    def get_grounding_boxes(self, image, query, threshold=0.1):
        """
        Uses OWL-ViT to find bounding boxes.
        """
        inputs = self.owl_processor(text=[[query]], images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.owl_model(**inputs)
        
        target_sizes = torch.Tensor([image.size[::-1]])
        results = self.owl_processor.post_process_object_detection(outputs=outputs, target_sizes=target_sizes, threshold=threshold)[0]

        boxes = results["boxes"].cpu().numpy().tolist()
        scores = results["scores"].cpu().numpy().tolist()
        labels = [query] * len(boxes)

        print(f"OWL-ViT found {len(boxes)} matches for '{query}'")
        
        return {
            'bboxes': boxes,
            'labels': labels,
            'scores': scores
        }

    def get_description(self, image):
        """
        Uses Moondream2 to generate a detailed description.
        """
        print("Moondream2 is describing the image...")
        with torch.no_grad():
            image_embeds = self.md_model.encode_image(image)
            description = self.md_model.answer_question(image_embeds, "Describe this image in detail.", self.md_tokenizer)
        return description

    def ask_question(self, image, question):
        """
        Uses Moondream2 to answer a visual question.
        """
        print(f"Moondream2 is answering: {question}")
        with torch.no_grad():
            image_embeds = self.md_model.encode_image(image)
            answer = self.md_model.answer_question(image_embeds, question, self.md_tokenizer)
        return answer

if __name__ == "__main__":
    # Quick test stub
    pass
