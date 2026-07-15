"""FruitDiseaseNet deployment package."""

from .inference import FruitDiseasePredictor
from .storage import StorageManager

__all__ = ["FruitDiseasePredictor", "StorageManager"]
