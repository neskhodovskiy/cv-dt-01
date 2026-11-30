"""Fixed-prompt SAM3 adapter for the label matching experiment."""
import numpy as np
import torch
from PIL import Image


class Sam3Segmenter:
    model_id = "facebook/sam3"
    threshold = 0.5
    mask_threshold = 0.5

    def __init__(self, device, classes, revision=None):
        if not isinstance(classes, dict) or not classes or any(
            not isinstance(name, str) or not name.strip()
            or not isinstance(prompt, str) or not prompt.strip()
            for name, prompt in classes.items()
        ):
            raise ValueError("SAM3 classes must map non-empty class names to non-empty text prompts")
        self.classes = dict(classes)
        self.prompts = tuple(self.classes.values())
        self.num_classes = len(self.classes) + 1  # Class 0 is unassigned background.
        from transformers import Sam3Model, Sam3Processor
        self.device = device
        self.processor = Sam3Processor.from_pretrained(self.model_id, revision=revision or "main")
        self.model = Sam3Model.from_pretrained(self.model_id, revision=revision or "main").eval().to(device)

    @torch.inference_mode()
    def __call__(self, path):
        with Image.open(path) as source:
            image = source.convert("RGB")
        labels = np.zeros((image.height, image.width), dtype=np.int32)
        confidence = np.zeros(labels.shape, dtype=np.float32)
        # Encode the image once, then reuse its vision features for every class.
        image_inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        vision_embeds = self.model.get_vision_features(pixel_values=image_inputs.pixel_values)
        for category, prompt in enumerate(self.prompts, start=1):
            text_inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            outputs = self.model(vision_embeds=vision_embeds, **text_inputs)
            result = self.processor.post_process_instance_segmentation(
                outputs, threshold=self.threshold, mask_threshold=self.mask_threshold,
                target_sizes=[(image.height, image.width)],
            )[0]
            for mask, score in zip(result["masks"], result["scores"]):
                region = mask.cpu().numpy().astype(bool)
                score = float(score.item())
                replace = region & (score > confidence)
                labels[replace] = category
                confidence[replace] = score
        return labels
