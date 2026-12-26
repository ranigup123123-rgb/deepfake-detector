import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.labels import find_fake_index

MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"


class DeepfakeClassifier:
    def __init__(self, model_id=MODEL_ID, device=None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = (
            AutoModelForImageClassification.from_pretrained(model_id)
            .to(self.device)
            .eval()
        )
        # Decide which output index means "fake" from the model's own labels
        self.fake_idx = find_fake_index(self.model.config.id2label)

    @torch.no_grad()
    def predict_fake_prob(self, pil_images, batch_size=16):
        """Return P(fake) in [0, 1] for each PIL image."""
        scores = []
        for i in range(0, len(pil_images), batch_size):
            batch = [im.convert("RGB") for im in pil_images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[:, self.fake_idx]
            scores.extend(probs.cpu().tolist())
        return scores

    def close(self):
        """Free GPU/CPU memory (used when comparing several models)."""
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache() 