import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers, regularizers  # noqa: E402

from src.hand_features import iter_image_files  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "archive"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "modelo"
AUTOTUNE = tf.data.AUTOTUNE


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina uma CNN com augmentation para imagens de Libras."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, type=Path)
    parser.add_argument("--train-dir", default=None, type=Path)
    parser.add_argument("--test-dir", default=None, type=Path)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, type=Path)
    parser.add_argument("--model-name", default="libras_cnn.keras")
    parser.add_argument("--labels-name", default="labels_cnn.json")
    parser.add_argument("--img-size", default=128, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--epochs", default=16, type=int)
    parser.add_argument("--patience", default=5, type=int)
    parser.add_argument("--learning-rate", default=1e-3, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument(
        "--max-por-classe",
        default=500,
        type=int,
        help="Limite de imagens de treino por letra. Use 0 para treinar com tudo.",
    )
    parser.add_argument(
        "--max-teste-por-classe",
        default=200,
        type=int,
        help="Limite de imagens de teste por letra. Use 0 para avaliar com tudo.",
    )
    parser.add_argument(
        "--model-size",
        default="medio",
        choices=["rapido", "medio", "completo"],
        help="Modelo rapido, medio ou completo. Medio e o padrao equilibrado.",
    )
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args()


def list_class_names(folder):
    return [path.name for path in sorted(Path(folder).iterdir()) if path.is_dir()]


def collect_image_paths(folder, class_names, max_per_class, seed):
    rng = np.random.default_rng(seed)
    file_paths = []
    targets = []
    counts = {}
    available_counts = {}

    for class_id, class_name in enumerate(class_names):
        class_dir = Path(folder) / class_name
        paths = list(iter_image_files(class_dir)) if class_dir.is_dir() else []
        available_counts[class_name] = len(paths)
        rng.shuffle(paths)
        if max_per_class > 0:
            paths = paths[:max_per_class]

        counts[class_name] = len(paths)
        file_paths.extend(str(path) for path in paths)
        targets.extend([class_id] * len(paths))

    if not file_paths:
        raise SystemExit(f"Nenhuma imagem encontrada em: {folder}")

    return file_paths, np.array(targets, dtype=np.int32), counts, available_counts


def split_train_validation(file_paths, targets, class_names, seed, validation_ratio=0.15):
    rng = np.random.default_rng(seed)
    train_paths = []
    train_targets = []
    val_paths = []
    val_targets = []
    train_counts = {class_name: 0 for class_name in class_names}
    val_counts = {class_name: 0 for class_name in class_names}

    targets = np.asarray(targets)
    for class_id, class_name in enumerate(class_names):
        indexes = np.where(targets == class_id)[0]
        rng.shuffle(indexes)
        if len(indexes) <= 1:
            train_indexes = indexes
            val_indexes = []
        else:
            val_size = max(1, int(round(len(indexes) * validation_ratio)))
            val_indexes = indexes[:val_size]
            train_indexes = indexes[val_size:]

        train_counts[class_name] = len(train_indexes)
        val_counts[class_name] = len(val_indexes)
        train_paths.extend(file_paths[index] for index in train_indexes)
        train_targets.extend([class_id] * len(train_indexes))
        val_paths.extend(file_paths[index] for index in val_indexes)
        val_targets.extend([class_id] * len(val_indexes))

    return (
        train_paths,
        np.array(train_targets, dtype=np.int32),
        val_paths,
        np.array(val_targets, dtype=np.int32),
        train_counts,
        val_counts,
    )


def build_class_weights(counts, class_names):
    total = sum(counts.values())
    class_count = len(class_names)
    if total == 0 or class_count == 0:
        return None

    weights = {}
    for index, class_name in enumerate(class_names):
        count = counts.get(class_name, 0)
        if count > 0:
            weights[index] = total / (class_count * count)
    return weights


def load_and_resize_image(path, label, image_size):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [image_size, image_size], method="bilinear")
    return tf.cast(image, tf.float32), label


def dataset_from_paths(file_paths, targets, image_size, batch_size, shuffle, seed):
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, targets))
    if shuffle:
        buffer_size = min(len(file_paths), 4096)
        dataset = dataset.shuffle(buffer_size, seed=seed, reshuffle_each_iteration=True)

    dataset = dataset.map(
        lambda path, label: load_and_resize_image(path, label, image_size),
        num_parallel_calls=AUTOTUNE,
    )
    options = tf.data.Options()
    options.experimental_deterministic = not shuffle
    return dataset.batch(batch_size).with_options(options)


def create_datasets(
    train_dir,
    test_dir,
    class_names,
    image_size,
    batch_size,
    seed,
    max_train_per_class,
    max_test_per_class,
):
    train_paths, train_targets, train_counts, available_train_counts = collect_image_paths(
        train_dir,
        class_names,
        max_train_per_class,
        seed,
    )

    if test_dir.is_dir():
        test_paths, test_targets, test_counts, available_test_counts = collect_image_paths(
            test_dir,
            class_names,
            max_test_per_class,
            seed + 1,
        )
        train_ds = dataset_from_paths(
            train_paths,
            train_targets,
            image_size,
            batch_size,
            shuffle=True,
            seed=seed,
        )
        test_ds = dataset_from_paths(
            test_paths,
            test_targets,
            image_size,
            batch_size,
            shuffle=False,
            seed=seed,
        )
        return {
            "train_ds": train_ds,
            "test_ds": test_ds,
            "evaluation_source": "test",
            "train_counts": train_counts,
            "test_counts": test_counts,
            "available_train_counts": available_train_counts,
            "available_test_counts": available_test_counts,
            "train_samples": len(train_paths),
            "test_samples": len(test_paths),
        }

    (
        split_train_paths,
        split_train_targets,
        val_paths,
        val_targets,
        split_train_counts,
        val_counts,
    ) = split_train_validation(train_paths, train_targets, class_names, seed)

    train_ds = dataset_from_paths(
        split_train_paths,
        split_train_targets,
        image_size,
        batch_size,
        shuffle=True,
        seed=seed,
    )
    test_ds = dataset_from_paths(
        val_paths,
        val_targets,
        image_size,
        batch_size,
        shuffle=False,
        seed=seed,
    )
    return {
        "train_ds": train_ds,
        "test_ds": test_ds,
        "evaluation_source": "validation_split",
        "train_counts": split_train_counts,
        "test_counts": val_counts,
        "available_train_counts": available_train_counts,
        "available_test_counts": None,
        "train_samples": len(split_train_paths),
        "test_samples": len(val_paths),
    }


def build_geometric_augmentation(seed):
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.04, fill_mode="reflect", seed=seed + 1),
            layers.RandomTranslation(0.06, 0.06, fill_mode="reflect", seed=seed + 2),
            layers.RandomZoom(
                height_factor=(-0.10, 0.10),
                width_factor=(-0.10, 0.10),
                fill_mode="reflect",
                seed=seed + 3,
            ),
        ],
        name="camera_geometric_augmentation",
    )


def random_blur(images, probability=0.10):
    blurred = tf.nn.avg_pool2d(images, ksize=3, strides=1, padding="SAME")
    should_blur = tf.random.uniform((tf.shape(images)[0], 1, 1, 1)) < probability
    return tf.where(should_blur, blurred, images)


def random_noise(images, probability=0.15):
    stddev = tf.random.uniform((), minval=2.0, maxval=6.0)
    noisy = images + tf.random.normal(tf.shape(images), stddev=stddev)
    should_noise = tf.random.uniform((tf.shape(images)[0], 1, 1, 1)) < probability
    return tf.where(should_noise, noisy, images)


def augment_for_webcam(images, labels, geometric_augmentation):
    images = tf.cast(images, tf.float32)
    images = geometric_augmentation(images, training=True)
    images = tf.image.random_brightness(images, max_delta=22.0)
    images = tf.image.random_contrast(images, lower=0.75, upper=1.30)
    images = random_blur(images)
    images = random_noise(images)
    images = tf.clip_by_value(images, 0.0, 255.0)
    return images, labels


def prepare_datasets(train_ds, test_ds, seed):
    geometric_augmentation = build_geometric_augmentation(seed)
    train_ds = train_ds.map(
        lambda images, labels: augment_for_webcam(images, labels, geometric_augmentation),
        num_parallel_calls=AUTOTUNE,
    )
    train_ds = train_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, test_ds


def conv_block(inputs, filters, weight_decay, dropout, separable=True):
    regularizer = regularizers.l2(weight_decay)
    layer_class = layers.SeparableConv2D if separable else layers.Conv2D
    kwargs = {
        "padding": "same",
        "use_bias": False,
    }
    if separable:
        kwargs["depthwise_regularizer"] = regularizer
        kwargs["pointwise_regularizer"] = regularizer
    else:
        kwargs["kernel_regularizer"] = regularizer

    x = layer_class(filters, 3, **kwargs)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_model(image_size, num_classes, weight_decay, model_size):
    regularizer = regularizers.l2(weight_decay)
    inputs = keras.Input(shape=(image_size, image_size, 3), name="imagem_mao")

    x = layers.Rescaling(1.0 / 255.0)(inputs)
    if model_size == "completo":
        blocks = [(32, 0.15), (64, 0.20), (128, 0.30), (192, 0.35)]
        dense_units = 192
        final_dropout = 0.50
    elif model_size == "rapido":
        blocks = [(16, 0.10), (32, 0.15), (64, 0.25), (96, 0.30)]
        dense_units = 96
        final_dropout = 0.40
    else:
        blocks = [(24, 0.10), (48, 0.15), (96, 0.22), (144, 0.30)]
        dense_units = 144
        final_dropout = 0.45

    for filters, dropout in blocks:
        x = conv_block(x, filters, weight_decay, dropout, separable=True)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, use_bias=False, kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(final_dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="letra")(x)

    return keras.Model(inputs, outputs, name=f"libras_cnn_{model_size}")


def print_top_confusions(model, dataset, class_names):
    y_true = []
    y_pred = []

    for images, labels in dataset:
        probabilities = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().astype(int).tolist())
        y_pred.extend(np.argmax(probabilities, axis=1).astype(int).tolist())

    errors = {}
    for expected_id, predicted_id in zip(y_true, y_pred):
        if expected_id == predicted_id:
            continue
        key = (class_names[expected_id], class_names[predicted_id])
        errors[key] = errors.get(key, 0) + 1

    if not errors:
        print("Nenhuma confusao encontrada no conjunto de avaliacao.")
        return

    print("Principais confusoes:")
    for (expected, predicted), count in sorted(errors.items(), key=lambda item: item[1], reverse=True)[:10]:
        print(f"  {expected} -> {predicted}: {count}")


def main():
    args = parse_args()
    train_dir = args.train_dir or args.data_dir / "train"
    test_dir = args.test_dir or args.data_dir / "test"

    if not train_dir.is_dir():
        raise SystemExit(f"Pasta de treino nao encontrada: {train_dir}")

    tf.keras.utils.set_random_seed(args.seed)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    class_names = list_class_names(train_dir)
    if not class_names:
        raise SystemExit(f"Nenhuma classe encontrada em: {train_dir}")

    dataset_info = create_datasets(
        train_dir,
        test_dir,
        class_names,
        args.img_size,
        args.batch_size,
        args.seed,
        args.max_por_classe,
        args.max_teste_por_classe,
    )
    raw_train_ds = dataset_info["train_ds"]
    raw_test_ds = dataset_info["test_ds"]
    evaluation_source = dataset_info["evaluation_source"]
    train_counts = dataset_info["train_counts"]
    class_weights = build_class_weights(train_counts, class_names)
    train_ds, test_ds = prepare_datasets(raw_train_ds, raw_test_ds, args.seed)

    model = build_model(
        image_size=args.img_size,
        num_classes=len(class_names),
        weight_decay=args.weight_decay,
        model_size=args.model_size,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model_path = args.model_dir / args.model_name
    labels_path = args.model_dir / args.labels_name
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=args.patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=max(2, args.patience // 2),
            min_lr=1e-6,
        ),
    ]

    print(f"Treinando CNN em modo {args.model_size}...")
    print(f"Classes: {len(class_names)}")
    print(f"Amostras de treino usadas: {dataset_info['train_samples']}")
    print(f"Amostras de avaliacao usadas: {dataset_info['test_samples']}")
    print(f"Imagem: {args.img_size}x{args.img_size} | batch: {args.batch_size} | epocas: {args.epochs}")
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        shuffle=False,
    )

    loss, accuracy = model.evaluate(test_ds, verbose=2)
    print(f"Acuracia de avaliacao: {accuracy * 100:.2f}%")
    print_top_confusions(model, test_ds, class_names)

    model.save(model_path)
    metadata = {
        "labels": class_names,
        "label_to_id": {label: index for index, label in enumerate(class_names)},
        "image_size": args.img_size,
        "model_type": "cnn_pixels_com_crop_mediapipe",
        "accuracy": float(accuracy),
        "loss": float(loss),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_dir": str(train_dir),
        "test_dir": str(test_dir) if test_dir.is_dir() else None,
        "evaluation_source": evaluation_source,
        "model_size": args.model_size,
        "max_por_classe": args.max_por_classe,
        "max_teste_por_classe": args.max_teste_por_classe,
        "train_samples": dataset_info["train_samples"],
        "test_samples": dataset_info["test_samples"],
        "train_counts": train_counts,
        "test_counts": dataset_info["test_counts"],
        "available_train_counts": dataset_info["available_train_counts"],
        "available_test_counts": dataset_info["available_test_counts"],
        "augmentation": {
            "flip": "horizontal",
            "rotation": "+/- 14 graus",
            "translation": "+/- 6%",
            "zoom": "+/- 10%",
            "brightness": "+/- 22",
            "contrast": "0.75 a 1.30",
            "blur": "media 3x3 probabilistica",
            "noise": "gaussiano probabilistico",
        },
        "regularization": {
            "dropout": {
                "rapido": [0.10, 0.15, 0.25, 0.30, 0.40],
                "medio": [0.10, 0.15, 0.22, 0.30, 0.45],
                "completo": [0.15, 0.20, 0.30, 0.35, 0.50],
            }[args.model_size],
            "l2": args.weight_decay,
            "batch_normalization": True,
            "early_stopping": True,
        },
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
    }
    labels_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"Modelo CNN salvo em: {model_path}")
    print(f"Labels CNN salvos em: {labels_path}")


if __name__ == "__main__":
    main()
