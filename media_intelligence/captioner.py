"""Caption generation using Florence-2 (selective processing).

Only processes images above a quality/hero threshold to save time.
Florence-2-base ONNX runs at ~2s per image on CPU.
Tasks: <DETAILED_CAPTION>, <OD> (object detection), <OCR>.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class FlorenceCaptioner:
    """Florence-2-based image captioner with selective processing."""

    def __init__(self, config_path: str | None = None):
        import yaml
        from pathlib import Path

        if config_path is None:
            config_path = Path(__file__).parent.parent / "configs" / "models.yaml"
        with open(config_path) as f:
            self._config = yaml.safe_load(f)["captioning"]

        self._model = None
        self._processor = None
        self._initialized = False

    def initialize(self) -> None:
        """Load Florence-2 model. Uses PyTorch CPU by default."""
        if self._initialized:
            return

        logger.info("Loading Florence-2 base model for captioning...")

        try:
            from transformers import AutoModelForCausalLM, AutoProcessor

            model_id = self._config.get("model_id", "microsoft/Florence-2-base")

            self._model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype="float32",
            ).to("cpu")
            self._model.eval()

            self._processor = AutoProcessor.from_pretrained(
                model_id,
                trust_remote_code=True,
            )

            self._initialized = True
            logger.info("✓ Florence-2 base loaded")
        except Exception as e:
            logger.error(f"Failed to load Florence-2: {e}")
            raise

    def generate_caption(self, image_path: str, task: str = "<DETAILED_CAPTION>") -> str:
        """Generate a caption for an image.

        Args:
            image_path: Path to image file.
            task: One of <CAPTION>, <DETAILED_CAPTION>, <MORE_DETAILED_CAPTION>, <OD>, <OCR>.

        Returns:
            Caption text string.
        """
        if not self._initialized:
            self.initialize()

        import torch

        img = Image.open(image_path).convert("RGB")

        inputs = self._processor(
            text=task,
            images=img,
            return_tensors="pt",
        ).to("cpu")

        with torch.no_grad():
            generated_ids = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=256,
                num_beams=3,
                do_sample=False,
            )

        generated_text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]

        # Clean up task prefix from output
        result = self._processor.post_process_generation(
            generated_text, task=task, image_size=(img.width, img.height)
        )

        return result.get(task, generated_text)

    def detect_objects(self, image_path: str) -> list[dict]:
        """Run object detection on an image.

        Returns list of objects with labels and bounding boxes.
        """
        if not self._initialized:
            self.initialize()

        result = self.generate_caption(image_path, task="<OD>")
        # Parse Florence-2 OD output format
        objects = self._parse_od_result(result)
        return objects

    def extract_text(self, image_path: str) -> str:
        """Extract OCR text from an image."""
        if not self._initialized:
            self.initialize()

        result = self.generate_caption(image_path, task="<OCR>")
        return result if isinstance(result, str) else str(result)

    def analyze(self, image_path: str) -> dict[str, Any]:
        """Full analysis: caption + objects + OCR.

        Returns dict with all extracted information.
        """
        if not self._initialized:
            self.initialize()

        try:
            caption = self.generate_caption(image_path, task="<DETAILED_CAPTION>")
            objects = self.detect_objects(image_path)
            ocr_text = self.extract_text(image_path)

            # Clean OCR — ignore if it returned noise
            if ocr_text and len(ocr_text.strip()) < 3:
                ocr_text = None

            return {
                "caption": caption if isinstance(caption, str) else str(caption),
                "detailed_caption": caption if isinstance(caption, str) else str(caption),
                "objects_jsonb": objects,
                "ocr_text": ocr_text,
            }
        except Exception as e:
            logger.error(f"Captioning failed for {image_path}: {e}")
            return {
                "caption": None,
                "detailed_caption": None,
                "objects_jsonb": [],
                "ocr_text": None,
            }

    def _parse_od_result(self, result: Any) -> list[dict]:
        """Parse Florence-2 object detection output into structured format."""
        objects = []
        try:
            if isinstance(result, dict) and "bboxes" in result and "labels" in result:
                for bbox, label in zip(result["bboxes"], result["labels"]):
                    objects.append({
                        "label": label,
                        "bbox": bbox if isinstance(bbox, list) else list(bbox),
                    })
            elif isinstance(result, str):
                # Try to parse text format
                pass
        except Exception:
            pass
        return objects

    def should_caption(
        self,
        hero_score: float | None = None,
        cover_probability: float | None = None,
        zero_shot_confidence: float | None = None,
    ) -> bool:
        """Determine if an image should be captioned based on quality scores.

        Only captions top-quality images to save processing time.
        """
        thresholds = self._config

        # Always caption if hero candidate
        if hero_score and hero_score > 0.5:
            return True

        # Caption if good cover probability
        if cover_probability and cover_probability > 0.3:
            return True

        # Caption if zero-shot was uncertain
        if zero_shot_confidence and zero_shot_confidence < 0.6:
            return True

        return False


# Singleton
_captioner: FlorenceCaptioner | None = None


def get_captioner() -> FlorenceCaptioner:
    """Get or create the global captioner instance."""
    global _captioner
    if _captioner is None:
        _captioner = FlorenceCaptioner()
    return _captioner
