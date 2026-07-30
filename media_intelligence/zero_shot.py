"""Zero-shot image classification using SigLIP/CLIP.

Classifies villa images across multiple dimensions:
- Indoor vs outdoor
- Room type (15 categories)
- Pool detection
- Sea view / Mountain view
- Golden hour / Blue hour / Night
- Drone/aerial shot detection
- Luxury amenities

All classification is done via text-image similarity scoring without training.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from media_intelligence.embeddings import EmbeddingEncoder, get_encoder

logger = logging.getLogger(__name__)


# Zero-shot classification label sets
# Labels must be DISTINCTIVE — avoid generic descriptions that match everything
ROOM_TYPE_LABELS = [
    "a photo of the outside of a luxury villa building exterior facade architecture",
    "a photo of a swimming pool with blue water and sun loungers",
    "a photo of a living room interior with sofas couches and TV",
    "a photo of a kitchen interior with cabinets countertops and appliances",
    "a photo of a dining room interior with a dining table and chairs",
    "a photo of a bedroom interior with a bed and bedding pillows",
    "a photo of a bathroom interior with sink mirror shower toilet",
    "a photo of an outdoor terrace patio with outdoor furniture",
    "a photo of a garden with green plants trees and landscaping",
    "a photo of a balcony with railing overlooking a view",
    "a photo showing the sea ocean water from a coastal property",
    "a photo showing mountains peaks in the background landscape",
    "a photo taken from high above looking down aerial drone perspective",
    "a photo of a luxury villa feature like sauna jacuzzi gym hammam",
    "a photo of an indoor room with furniture and decoration",
]

ROOM_TYPE_NAMES = [
    "Exterior", "Pool Area", "Living Room", "Kitchen", "Dining Room",
    "Bedroom", "Bathroom", "Terrace", "Garden", "Balcony",
    "Sea View", "Mountain View", "Aerial View", "Amenities", "Unknown",
]

SCENE_LABELS = {
    "indoor_outdoor": {
        "labels": [
            "interior of a room with walls ceiling furniture and no sky visible",
            "outside exterior with sky clouds sun nature visible outdoors",
        ],
        "names": ["indoor", "outdoor"],
    },
    "pool": {
        "labels": [
            "a swimming pool filled with blue turquoise water clearly visible",
            "no swimming pool or water visible anywhere in this image",
        ],
        "names": ["pool", "no_pool"],
    },
    "sea_view": {
        "labels": [
            "the sea or ocean is clearly visible on the horizon with blue water",
            "no sea or ocean water visible anywhere in this image",
        ],
        "names": ["sea_view", "no_sea_view"],
    },
    "mountain_view": {
        "labels": [
            "mountains or large hills clearly visible against the sky",
            "no mountains visible anywhere in this image",
        ],
        "names": ["mountain_view", "no_mountain_view"],
    },
    "golden_hour": {
        "labels": [
            "warm golden orange sunset sunlight casting long shadows outside",
            "normal daylight or artificial indoor lighting not golden hour",
        ],
        "names": ["golden_hour", "normal_light"],
    },
    "drone_shot": {
        "labels": [
            "looking straight down from very high above, aerial bird eye view",
            "photo taken from normal eye level standing on the ground",
        ],
        "names": ["drone", "ground_level"],
    },
    "night": {
        "labels": [
            "darkness outside at night with artificial lights or dark sky",
            "bright daylight or well lit indoor space not at night",
        ],
        "names": ["night", "daytime"],
    },
}


class ZeroShotClassifier:
    """Zero-shot image classifier using embedding similarity."""

    def __init__(self, encoder: EmbeddingEncoder | None = None):
        self._encoder = encoder
        self._room_text_embeddings: list[np.ndarray] | None = None
        self._scene_embeddings: dict[str, list[np.ndarray]] = {}
        self._initialized = False

    @property
    def encoder(self) -> EmbeddingEncoder:
        if self._encoder is None:
            self._encoder = get_encoder()
        return self._encoder

    def initialize(self) -> None:
        """Pre-compute text embeddings for all classification labels."""
        if self._initialized:
            return

        logger.info("Pre-computing zero-shot classification embeddings...")

        # Room type embeddings
        self._room_text_embeddings = []
        for label in ROOM_TYPE_LABELS:
            emb = self.encoder.encode_text(label)
            self._room_text_embeddings.append(emb)

        # Scene embeddings
        for category, data in SCENE_LABELS.items():
            embeddings = []
            for label in data["labels"]:
                emb = self.encoder.encode_text(label)
                embeddings.append(emb)
            self._scene_embeddings[category] = embeddings

        self._initialized = True
        logger.info("✓ Zero-shot classification ready")

    def classify_room_type(self, image_embedding: np.ndarray) -> dict[str, Any]:
        """Classify room type from image embedding.

        Returns dict with room_type and confidence.
        If top label is 'Amenities' but confidence is low and #2 is more specific, uses #2.
        """
        if not self._initialized:
            self.initialize()

        similarities = []
        for text_emb in self._room_text_embeddings:
            sim = float(np.dot(image_embedding, text_emb))
            similarities.append(sim)

        # Sort by similarity
        ranked = sorted(
            [(ROOM_TYPE_NAMES[i], similarities[i]) for i in range(len(similarities))],
            key=lambda x: x[1], reverse=True
        )

        best_label, best_score = ranked[0]
        second_label, second_score = ranked[1]

        # If "Amenities" wins but confidence is low and runner-up is specific, promote runner-up
        if best_label == "Amenities" and best_score < 0.32 and second_label != "Amenities":
            best_label = second_label
            best_score = second_score

        # If confidence too low overall, mark as Unknown
        if best_score < 0.22:
            best_label = "Unknown"

        return {
            "room_type": best_label,
            "confidence": round(best_score, 3),
            "top_3": [
                {"label": label, "score": round(float(s), 3)}
                for label, s in ranked[:3]
            ],
        }

    def classify_scene(self, image_embedding: np.ndarray) -> dict[str, Any]:
        """Classify scene attributes (pool, views, lighting, drone, etc.).

        Returns dict with all scene attributes and confidences.
        """
        if not self._initialized:
            self.initialize()

        results = {}
        for category, data in SCENE_LABELS.items():
            embeddings = self._scene_embeddings[category]
            sims = [float(np.dot(image_embedding, emb)) for emb in embeddings]
            best_idx = int(np.argmax(sims))
            confidence = round(float(np.max(sims)), 3)

            results[category] = {
                "label": data["names"][best_idx],
                "confidence": confidence,
            }

        return results

    def classify(self, image_path: str | np.ndarray) -> dict[str, Any]:
        """Full classification for an image.

        If given a path, loads and embeds the image first.
        If given an embedding, uses it directly.
        Filename heuristics supplement CLIP scores for known patterns.

        Returns complete classification dict.
        """
        if isinstance(image_path, str):
            embedding = self.encoder.encode_image(image_path)
            filename = image_path.upper()
        else:
            embedding = image_path
            filename = ""

        room = self.classify_room_type(embedding)
        scene = self.classify_scene(embedding)

        # Filename heuristics to supplement CLIP classification
        is_drone = scene["drone_shot"]["label"] == "drone"
        if not is_drone and "DJI_" in filename:
            is_drone = True  # DJI prefix = drone shot
        if "DRONE" in filename or "AERIAL" in filename or "HAVA" in filename:
            is_drone = True

        # Override room type for known DJI files
        room_type = room["room_type"]
        if "DJI_" in filename and room_type == "Amenities":
            room_type = "Aerial View"

        return {
            "indoor_outdoor": scene["indoor_outdoor"]["label"],
            "room_type": room_type,
            "room_type_confidence": room["confidence"],
            "is_pool": scene["pool"]["label"] == "pool",
            "has_sea_view": scene["sea_view"]["label"] == "sea_view",
            "has_mountain_view": scene["mountain_view"]["label"] == "mountain_view",
            "is_golden_hour": scene["golden_hour"]["label"] == "golden_hour",
            "is_drone_shot": is_drone,
            "is_night": scene["night"]["label"] == "night",
            "scene_labels": [
                k for k, v in scene.items()
                if v["confidence"] > 0.45 and v["label"] not in ("no_pool", "no_sea_view", "no_mountain_view", "normal_light", "daytime", "ground_level")
            ],
            "confidence_jsonb": {
                "room_type": room["confidence"],
                "top_3_rooms": room["top_3"],
                "indoor_outdoor": scene["indoor_outdoor"]["confidence"],
                "pool": scene["pool"]["confidence"],
                "sea_view": scene["sea_view"]["confidence"],
                "mountain_view": scene["mountain_view"]["confidence"],
                "golden_hour": scene["golden_hour"]["confidence"],
                "drone": scene["drone_shot"]["confidence"],
                "night": scene["night"]["confidence"],
            },
        }


# Singleton
_classifier: ZeroShotClassifier | None = None


def get_classifier() -> ZeroShotClassifier:
    """Get or create the global zero-shot classifier."""
    global _classifier
    if _classifier is None:
        _classifier = ZeroShotClassifier()
        _classifier.initialize()
    return _classifier
