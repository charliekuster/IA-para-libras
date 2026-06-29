import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras  # noqa: E402

from src.hand_crop import crop_hand  # noqa: E402
from src.mediapipe_hands import (  # noqa: E402
    DEFAULT_HAND_LANDMARKER_MODEL,
    RUNNING_MODE_VIDEO,
    create_hand_landmarker,
    detect_video,
    draw_hand_landmarks,
)
from tradutor_libras_tempo_real import apply_action, draw_header, draw_history  # noqa: E402


DEFAULT_MODEL_PATH = Path("modelo/libras_cnn.keras")
DEFAULT_LABELS_PATH = Path("modelo/labels_cnn.json")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tradutor de Libras com CNN, crop da mao e webcam."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, type=Path)
    parser.add_argument("--labels", default=DEFAULT_LABELS_PATH, type=Path)
    parser.add_argument("--hand-model", default=DEFAULT_HAND_LANDMARKER_MODEL, type=Path)
    parser.add_argument("--camera", default=0, type=int)
    parser.add_argument("--cooldown", default=2.0, type=float)
    parser.add_argument("--img-size", default=None, type=int)
    parser.add_argument("--crop-margin", default=0.35, type=float)
    parser.add_argument("--min-confidence", default=0.70, type=float)
    parser.add_argument("--suavizacao", default=5, type=int)
    parser.add_argument("--mostrar-crop", action="store_true")
    parser.add_argument("--min-detection-confidence", default=0.7, type=float)
    parser.add_argument("--min-tracking-confidence", default=0.7, type=float)
    return parser.parse_args()


def load_labels(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Arquivo de labels CNN nao encontrado: {path}. Rode treinar_cnn.py primeiro."
        )

    metadata = json.loads(path.read_text(encoding="utf-8"))
    labels = metadata.get("labels", [])
    image_size = metadata.get("image_size")
    if not labels or not image_size:
        raise ValueError(f"Arquivo de labels CNN invalido: {path}")
    return metadata, labels


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Modelo CNN nao encontrado: {path}. Rode treinar_cnn.py primeiro."
        )
    return keras.models.load_model(path, compile=False)


def predict_crop(model, labels, crop_bgr, image_size):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(crop_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    probabilities = model.predict(batch, verbose=0)[0]
    predicted_id = int(np.argmax(probabilities))
    letter = labels[predicted_id] if 0 <= predicted_id < len(labels) else "?"
    confidence = float(probabilities[predicted_id])
    return letter, confidence, probabilities


def smooth_probabilities(probability_history, labels, min_confidence):
    if not probability_history:
        return "", 0.0

    probabilities = np.mean(np.stack(probability_history, axis=0), axis=0)
    predicted_id = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_id])
    if confidence < min_confidence:
        return "", confidence

    letter = labels[predicted_id] if 0 <= predicted_id < len(labels) else "?"
    return letter, confidence


def main():
    args = parse_args()
    metadata, labels = load_labels(args.labels)
    image_size = args.img_size or int(metadata["image_size"])
    model = load_model(args.model)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Nao foi possivel abrir a camera {args.camera}.")

    text_history = ""
    current_letter = ""
    current_confidence = 0.0
    last_action = ""
    last_action_time = 0.0
    last_timestamp_ms = 0
    probability_history = deque(maxlen=max(1, args.suavizacao))

    hands = create_hand_landmarker(
        args.hand_model,
        running_mode=RUNNING_MODE_VIDEO,
        num_hands=2,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            hand_landmarks_list = detect_video(hands, frame, timestamp_ms)
            hand_count = len(hand_landmarks_list)

            for hand_landmarks in hand_landmarks_list:
                draw_hand_landmarks(frame, hand_landmarks)

            now = time.time()
            cooldown_left = max(0.0, args.cooldown - (now - last_action_time))

            if hand_count == 1:
                crop, bbox = crop_hand(
                    frame,
                    hand_landmarks_list[0],
                    margin=args.crop_margin,
                )
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 170, 255), 2)

                if crop is not None:
                    _, raw_confidence, probabilities = predict_crop(
                        model,
                        labels,
                        crop,
                        image_size,
                    )
                    if raw_confidence >= args.min_confidence * 0.75:
                        probability_history.append(probabilities)
                    else:
                        probability_history.clear()

                    current_letter, current_confidence = smooth_probabilities(
                        probability_history,
                        labels,
                        args.min_confidence,
                    )

                    if args.mostrar_crop:
                        cv2.imshow("Crop da mao", crop)
                else:
                    probability_history.clear()
                    current_letter = ""
                    current_confidence = 0.0
            else:
                probability_history.clear()
                current_letter = ""
                current_confidence = 0.0

            if cooldown_left <= 0.0:
                if (
                    hand_count == 1
                    and current_letter
                    and current_confidence >= args.min_confidence
                ):
                    text_history = apply_action(text_history, "letter", current_letter)
                    last_action = f"+{current_letter}"
                    last_action_time = now
                elif hand_count == 0:
                    new_history = apply_action(text_history, "space")
                    if new_history != text_history:
                        text_history = new_history
                        last_action = "espaco"
                        last_action_time = now
                elif hand_count >= 2:
                    text_history = apply_action(text_history, "backspace")
                    last_action = "apagar"
                    last_action_time = now

            cooldown_left = max(0.0, args.cooldown - (time.time() - last_action_time))
            draw_header(frame, current_letter, current_confidence, hand_count, cooldown_left, last_action)
            draw_history(frame, text_history)

            cv2.imshow("Tradutor de Libras CNN - Tempo Real", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                text_history = ""
                last_action = "limpar"
                last_action_time = time.time()
    finally:
        hands.close()

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
