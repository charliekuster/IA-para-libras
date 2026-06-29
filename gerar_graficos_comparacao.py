import csv
import json
import os
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / ".cache" / "matplotlib"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))

import matplotlib.pyplot as plt  # noqa: E402


MODEL_DIR = PROJECT_ROOT / "modelo"
OUTPUT_DIR = PROJECT_ROOT / "resultados_graficos"


COLORS = {
    "knn": "#2563eb",
    "cnn": "#f97316",
    "green": "#16a34a",
    "red": "#dc2626",
    "gray": "#64748b",
    "purple": "#7c3aed",
}


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Grafico salvo: {path}")


def pct(value):
    if value is None:
        return 0.0
    return float(value) * 100.0


def class_values_from_stats(stats, labels, key="ok"):
    values = []
    for label in labels:
        item = stats.get(label, {})
        values.append(int(item.get(key, 0)))
    return np.array(values, dtype=np.int32)


def class_values_from_counts(counts, labels):
    return np.array([int(counts.get(label, 0)) for label in labels], dtype=np.int32)


def annotate_bars(ax, bars, suffix="", rotation=0):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}{suffix}" if isinstance(height, float) else f"{height}{suffix}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=rotation,
        )


def plot_accuracy_comparison(knn_meta, cnn_meta):
    knn_acc = pct(knn_meta.get("accuracy"))
    cnn_acc = pct(cnn_meta.get("accuracy"))
    accuracies = [knn_acc, cnn_acc]
    errors = [100.0 - knn_acc, 100.0 - cnn_acc]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Comparacao geral entre KNN e CNN", fontsize=15, fontweight="bold")

    bars = axes[0].bar(["KNN", "CNN"], accuracies, color=[COLORS["knn"], COLORS["cnn"]])
    axes[0].set_title("Acuracia de avaliacao")
    axes[0].set_ylabel("Acuracia (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", alpha=0.25)
    annotate_bars(axes[0], bars, "%")

    bars = axes[1].bar(["KNN", "CNN"], errors, color=[COLORS["knn"], COLORS["cnn"]])
    axes[1].set_title("Taxa de erro")
    axes[1].set_ylabel("Erro (%)")
    axes[1].set_ylim(0, max(errors) * 1.35 if max(errors) > 0 else 5)
    axes[1].grid(axis="y", alpha=0.25)
    annotate_bars(axes[1], bars, "%")

    save_figure(OUTPUT_DIR / "01_comparacao_acuracia_erro.png")


def plot_cost_comparison(knn_meta, cnn_meta):
    knn_features = int(knn_meta.get("feature_size", 63))
    image_size = int(cnn_meta.get("image_size", 128))
    cnn_features = image_size * image_size * 3
    values = [knn_features, cnn_features]
    memory_kb = [knn_features * 4 / 1024, cnn_features * 4 / 1024]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.suptitle("Custo de entrada por amostra", fontsize=15, fontweight="bold")

    bars = axes[0].bar(["KNN\nlandmarks", "CNN\npixels"], values, color=[COLORS["knn"], COLORS["cnn"]])
    axes[0].set_title("Quantidade de valores na entrada")
    axes[0].set_ylabel("Valores numericos")
    axes[0].set_yscale("log")
    axes[0].grid(axis="y", alpha=0.25, which="both")
    for bar, value in zip(bars, values):
        axes[0].annotate(
            f"{value:,}".replace(",", "."),
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars = axes[1].bar(["KNN\nlandmarks", "CNN\npixels"], memory_kb, color=[COLORS["knn"], COLORS["cnn"]])
    axes[1].set_title("Memoria aproximada da entrada")
    axes[1].set_ylabel("KB por amostra em float32")
    axes[1].set_yscale("log")
    axes[1].grid(axis="y", alpha=0.25, which="both")
    for bar, value in zip(bars, memory_kb):
        axes[1].annotate(
            f"{value:.2f} KB",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    save_figure(OUTPUT_DIR / "02_comparacao_custo_entrada.png")


def plot_class_samples(knn_meta, cnn_meta, labels):
    x = np.arange(len(labels))
    width = 0.38

    knn_train = class_values_from_stats(knn_meta.get("train_stats", {}), labels)
    cnn_train = class_values_from_counts(cnn_meta.get("train_counts", {}), labels)
    knn_test = class_values_from_stats(knn_meta.get("test_stats", {}), labels)
    cnn_test = class_values_from_counts(cnn_meta.get("test_counts", {}), labels)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Amostras usadas por classe", fontsize=15, fontweight="bold")

    axes[0].bar(x - width / 2, knn_train, width, label="KNN", color=COLORS["knn"])
    axes[0].bar(x + width / 2, cnn_train, width, label="CNN", color=COLORS["cnn"])
    axes[0].set_title("Treino")
    axes[0].set_ylabel("Amostras")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - width / 2, knn_test, width, label="KNN", color=COLORS["knn"])
    axes[1].bar(x + width / 2, cnn_test, width, label="CNN", color=COLORS["cnn"])
    axes[1].set_title("Avaliacao")
    axes[1].set_ylabel("Amostras")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    save_figure(OUTPUT_DIR / "03_amostras_por_classe.png")


def plot_knn_hand_detection(knn_meta, labels):
    train_stats = knn_meta.get("train_stats", {})
    test_stats = knn_meta.get("test_stats", {})
    train_ok = class_values_from_stats(train_stats, labels, "ok")
    train_missed = class_values_from_stats(train_stats, labels, "sem_mao")
    test_ok = class_values_from_stats(test_stats, labels, "ok")
    test_missed = class_values_from_stats(test_stats, labels, "sem_mao")

    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Qualidade da deteccao de mao no metodo KNN", fontsize=15, fontweight="bold")

    axes[0].bar(x, train_ok, color=COLORS["green"], label="Amostras uteis")
    axes[0].bar(x, train_missed, bottom=train_ok, color=COLORS["red"], label="Ignoradas")
    axes[0].set_title("Treino")
    axes[0].set_ylabel("Quantidade")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, test_ok, color=COLORS["green"], label="Amostras uteis")
    axes[1].bar(x, test_missed, bottom=test_ok, color=COLORS["red"], label="Ignoradas")
    axes[1].set_title("Avaliacao")
    axes[1].set_ylabel("Quantidade")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    save_figure(OUTPUT_DIR / "04_knn_deteccao_mao.png")


def plot_cnn_history(cnn_meta):
    history = cnn_meta.get("history", {})
    if not history:
        print("Historico da CNN nao encontrado; pulando grafico de historico.")
        return

    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs = np.arange(1, max(len(acc), len(val_acc), len(loss), len(val_loss)) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("Evolucao do treinamento da CNN", fontsize=15, fontweight="bold")

    if acc:
        axes[0].plot(epochs[: len(acc)], np.array(acc) * 100, marker="o", label="Treino", color=COLORS["cnn"])
    if val_acc:
        axes[0].plot(epochs[: len(val_acc)], np.array(val_acc) * 100, marker="o", label="Validacao", color=COLORS["knn"])
    axes[0].set_title("Acuracia por epoca")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Acuracia (%)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    if loss:
        axes[1].plot(epochs[: len(loss)], loss, marker="o", label="Treino", color=COLORS["cnn"])
    if val_loss:
        axes[1].plot(epochs[: len(val_loss)], val_loss, marker="o", label="Validacao", color=COLORS["knn"])
    axes[1].set_title("Loss por epoca")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    save_figure(OUTPUT_DIR / "05_historico_treinamento_cnn.png")


def plot_cnn_accuracy_histogram(cnn_meta):
    history = cnn_meta.get("history", {})
    acc = np.array(history.get("accuracy", []), dtype=np.float32) * 100
    val_acc = np.array(history.get("val_accuracy", []), dtype=np.float32) * 100
    if len(acc) == 0 and len(val_acc) == 0:
        return

    plt.figure(figsize=(9, 4.8))
    if len(acc) > 0:
        plt.hist(acc, bins=min(8, len(acc)), alpha=0.65, label="Treino", color=COLORS["cnn"])
    if len(val_acc) > 0:
        plt.hist(val_acc, bins=min(8, len(val_acc)), alpha=0.65, label="Validacao", color=COLORS["knn"])
    plt.title("Distribuicao das acuracias da CNN por epoca", fontsize=14, fontweight="bold")
    plt.xlabel("Acuracia (%)")
    plt.ylabel("Quantidade de epocas")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    save_figure(OUTPUT_DIR / "06_histograma_acuracia_cnn.png")


def plot_summary_table(knn_meta, cnn_meta):
    knn_acc = pct(knn_meta.get("accuracy"))
    cnn_acc = pct(cnn_meta.get("accuracy"))
    knn_features = int(knn_meta.get("feature_size", 63))
    image_size = int(cnn_meta.get("image_size", 128))
    cnn_features = image_size * image_size * 3
    knn_train = sum(class_values_from_stats(knn_meta.get("train_stats", {}), knn_meta.get("labels", [])))
    knn_test = sum(class_values_from_stats(knn_meta.get("test_stats", {}), knn_meta.get("labels", [])))

    rows = [
        ["Metrica", "KNN + landmarks", "CNN + pixels/crop"],
        ["Acuracia", f"{knn_acc:.2f}%", f"{cnn_acc:.2f}%"],
        ["Taxa de erro", f"{100 - knn_acc:.2f}%", f"{100 - cnn_acc:.2f}%"],
        ["Entrada por amostra", f"{knn_features} valores", f"{cnn_features:,} valores".replace(",", ".")],
        ["Treino usado", f"{knn_train} amostras", f"{cnn_meta.get('train_samples', 0)} amostras"],
        ["Avaliacao usada", f"{knn_test} amostras", f"{cnn_meta.get('test_samples', 0)} amostras"],
        ["Modelo salvo", "libras_knn.xml", "libras_cnn.keras"],
    ]

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.axis("off")
    table = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold")
        elif col == 1:
            cell.set_facecolor("#dbeafe")
        elif col == 2:
            cell.set_facecolor("#ffedd5")

    plt.title("Resumo comparativo para discussao", fontsize=15, fontweight="bold", pad=18)
    save_figure(OUTPUT_DIR / "07_tabela_resumo_comparativo.png")


def write_summary_csv(knn_meta, cnn_meta):
    knn_acc = float(knn_meta.get("accuracy", 0.0))
    cnn_acc = float(cnn_meta.get("accuracy", 0.0))
    image_size = int(cnn_meta.get("image_size", 128))
    rows = [
        {
            "tecnica": "KNN_landmarks",
            "acuracia": knn_acc,
            "erro": 1.0 - knn_acc,
            "entrada_valores": int(knn_meta.get("feature_size", 63)),
            "train_samples": int(sum(class_values_from_stats(knn_meta.get("train_stats", {}), knn_meta.get("labels", [])))),
            "test_samples": int(sum(class_values_from_stats(knn_meta.get("test_stats", {}), knn_meta.get("labels", [])))),
        },
        {
            "tecnica": "CNN_pixels_crop",
            "acuracia": cnn_acc,
            "erro": 1.0 - cnn_acc,
            "entrada_valores": image_size * image_size * 3,
            "train_samples": int(cnn_meta.get("train_samples", 0)),
            "test_samples": int(cnn_meta.get("test_samples", 0)),
        },
    ]
    path = OUTPUT_DIR / "resumo_comparativo.csv"
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Tabela CSV salva: {path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    knn_meta = load_json(MODEL_DIR / "labels.json")
    cnn_meta = load_json(MODEL_DIR / "labels_cnn.json")
    labels = knn_meta.get("labels") or cnn_meta.get("labels") or []

    if not labels:
        raise SystemExit("Nenhuma lista de labels encontrada em modelo/labels.json ou modelo/labels_cnn.json.")

    plot_accuracy_comparison(knn_meta, cnn_meta)
    plot_cost_comparison(knn_meta, cnn_meta)
    plot_class_samples(knn_meta, cnn_meta, labels)
    plot_knn_hand_detection(knn_meta, labels)
    plot_cnn_history(cnn_meta)
    plot_cnn_accuracy_histogram(cnn_meta)
    plot_summary_table(knn_meta, cnn_meta)
    write_summary_csv(knn_meta, cnn_meta)

    print("\nGraficos gerados em:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
