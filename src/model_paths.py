from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAND_LANDMARKER_MODEL = PROJECT_ROOT / "modelos_mediapipe" / "hand_landmarker.task"
