import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from detector.eml_parser import EmailImage
from training.extract_image_features import ImageEncoder, WEIGHTS


IMAGE_MODEL = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "image_baseline"
    / "model.json"
)


class ImageDetector:
    def __init__(self, path: Path = IMAGE_MODEL) -> None:
        config = json.loads(path.read_text(encoding="utf-8"))
        self.coefficients = np.asarray(config["coefficients"], dtype=float)
        self.intercept = float(config["intercept"])
        self.threshold_logit = float(config["threshold_logit"])

        if config["weights"] != WEIGHTS.name:
            raise ValueError("Веса MobileNet отличаются от использованных при обучении.")
        if self.coefficients.shape != (config["feature_count"],):
            raise ValueError("Размер коэффициентов модели не совпадает с конфигурацией.")

        torch.set_num_threads(2)
        self.encoder = ImageEncoder()

    def analyze(self, image: EmailImage) -> dict:
        result = {
            "filename": image.filename,
            "content_type": image.content_type,
            "content_id": image.content_id,
            "inline": image.inline,
            "score": None,
            "flagged": None,
            "threshold": float(expit(self.threshold_logit)),
        }

        try:
            prepared = self.encoder.prepare(image.data)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            result["error"] = type(error).__name__
            result["explanation"] = "Изображение не удалось декодировать."
            return result

        features = self.encoder.encode_batch([prepared])[0]
        logit = float(features @ self.coefficients + self.intercept)
        score = float(expit(logit))
        flagged = logit >= self.threshold_logit

        result["score"] = score
        result["flagged"] = flagged
        comparison = "достигла порога" if flagged else "ниже порога"
        result["explanation"] = (
            f"Оценка классификатора по признакам MobileNet "
            f"{score:.3f}, {comparison} {result['threshold']:.3f}."
        )
        return result