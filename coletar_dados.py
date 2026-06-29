import argparse
import time
from pathlib import Path

import cv2


DEFAULT_OUTPUT_DIR = Path("archive")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Coleta imagens da webcam para treinar letras estaticas de Libras."
    )
    parser.add_argument("letra", help="Letra que sera coletada, por exemplo: A")
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, type=Path)
    parser.add_argument("--camera", default=0, type=int)
    parser.add_argument("--quantidade", default=300, type=int)
    parser.add_argument("--intervalo", default=0.15, type=float)
    parser.add_argument("--largura", default=1280, type=int)
    parser.add_argument("--altura", default=720, type=int)
    return parser.parse_args()


def next_index(folder):
    indexes = []
    for path in folder.iterdir() if folder.exists() else []:
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            indexes.append(int(path.stem))
        except ValueError:
            continue
    return max(indexes, default=0) + 1


def draw_hud(frame, letter, split, saved, total, recording):
    status = "gravando" if recording else "pausado"
    color = (80, 220, 120) if recording else (80, 180, 255)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 112), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"Letra: {letter} | Pasta: {split} | {saved}/{total}",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Status: {status} | espaco: iniciar/pausar | q ou Esc: sair",
        (24, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        color,
        2,
    )


def main():
    args = parse_args()
    letter = args.letra.strip().upper()
    if not letter:
        raise SystemExit("Informe uma letra valida.")

    output_folder = args.output_dir / args.split / letter
    output_folder.mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.largura)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.altura)
    if not camera.isOpened():
        raise SystemExit(f"Nao foi possivel abrir a camera {args.camera}.")

    index = next_index(output_folder)
    saved = 0
    recording = False
    last_save_at = 0.0

    print(f"Salvando imagens em: {output_folder}")
    print("Pressione espaco para iniciar/pausar. Pressione q ou Esc para sair.")

    try:
        while saved < args.quantidade:
            ok, frame = camera.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            preview = frame.copy()
            draw_hud(preview, letter, args.split, saved, args.quantidade, recording)
            cv2.imshow("Coleta de dados - Libras IA", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                recording = not recording
                last_save_at = 0.0

            now = time.time()
            if recording and now - last_save_at >= args.intervalo:
                output_path = output_folder / f"{index}.png"
                cv2.imwrite(str(output_path), frame)
                saved += 1
                index += 1
                last_save_at = now
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Coleta finalizada: {saved} imagem(ns) nova(s) em {output_folder}")


if __name__ == "__main__":
    main()
