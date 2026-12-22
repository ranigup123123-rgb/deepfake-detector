import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"


class DeepfakeClassifier:
    def __init__(self, model_id=MODEL_ID, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = (
            AutoModelForImageClassification.from_pretrained(model_id)
            .to(self.device)
            .eval()
        )

        # Find which output index means "fake" from the model config
        # (the labels are "Realism" and "Deepfake")
        id2label = self.model.config.id2label
        self.fake_idx = None
        for idx, label in id2label.items():
            if "fake" in label.lower():
                self.fake_idx = int(idx)
        if self.fake_idx is None:
            raise ValueError(f"No fake label found in {id2label}")

    @torch.no_grad()
    def predict_fake_prob(self, pil_images, batch_size=16):
        """Return P(fake) in [0, 1] for each PIL image."""
        scores = []
        for i in range(0, len(pil_images), batch_size):
            batch = pil_images[i:i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[:, self.fake_idx]
            scores.extend(probs.cpu().tolist())
        return scores