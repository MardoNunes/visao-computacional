"""
Prediz se uma célula está infectada por malária usando o modelo treinado.

Uso:
    python predict_malaria.py imagem.png
    python predict_malaria.py img1.png img2.jpg pasta_com_imagens/
    python predict_malaria.py imagem.png --model malaria_resnet50.keras --threshold 0.5

Observação: no treino, a classe 0 = parasitized (infectada) e 1 = uninfected (saudável).
A saída do modelo (sigmoid) é a probabilidade da célula ser 'uninfected'.
"""

import argparse
import os
import sys

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

IMG_SIZE = 128  # deve ser igual ao usado no treino
CLASS_NAMES = ["parasitized", "uninfected"]
VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def collect_images(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                if name.lower().endswith(VALID_EXT):
                    files.append(os.path.join(p, name))
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"Aviso: '{p}' não encontrado, ignorando.", file=sys.stderr)
    return files


def load_image(path):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(img, tf.float32)  # [0, 255]; a normalização está dentro do modelo


def main():
    parser = argparse.ArgumentParser(description="Classificação de malária em células")
    parser.add_argument("paths", nargs="+", help="imagens e/ou pastas com imagens")
    parser.add_argument("--model", default="malaria_resnet50.keras", help="caminho do modelo salvo")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="limiar para classificar como 'uninfected' (aumente para ser mais "
        "conservador e reduzir células infectadas classificadas como saudáveis)",
    )
    parser.add_argument("--save-plot", default=None, help="salva a visualização neste arquivo (ex.: pred.png)")
    parser.add_argument("--no-plot", action="store_true", help="não mostra a visualização")
    parser.add_argument(
        "--max-plot",
        type=int,
        default=16,
        help="máximo de imagens na visualização (evita figuras gigantes ao passar pastas grandes)",
    )
    args = parser.parse_args()

    files = collect_images(args.paths)
    if not files:
        sys.exit("Nenhuma imagem válida encontrada.")

    model = tf.keras.models.load_model(args.model)

    images = tf.stack([load_image(f) for f in files])
    probs_uninfected = model.predict(images, verbose=0).ravel()

    results = []
    for f, p in zip(files, probs_uninfected):
        label = CLASS_NAMES[1] if p >= args.threshold else CLASS_NAMES[0]
        confidence = p if label == "uninfected" else 1 - p
        results.append((f, label, confidence, p))
        print(f"{os.path.basename(f)}: {label} (confiança {confidence:.1%} | P(uninfected) = {p:.4f})")

    if args.no_plot and not args.save_plot:
        return

    if len(results) > args.max_plot:
        print(
            f"Visualização limitada às primeiras {args.max_plot} de {len(results)} imagens "
            "(use --max-plot para mudar ou --no-plot para desativar)."
        )
        files = files[: args.max_plot]
        results = results[: args.max_plot]

    n = len(files)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (f, label, conf, _) in zip(axes.ravel(), results):
        ax.imshow(plt.imread(f))
        color = "crimson" if label == "parasitized" else "seagreen"
        ax.set_title(f"{label}\n{conf:.1%}", color=color, fontsize=10)
    plt.tight_layout()

    if args.save_plot:
        plt.savefig(args.save_plot, dpi=150, bbox_inches="tight")
        print(f"Visualização salva em {args.save_plot}")
    if not args.no_plot:
        plt.show()


if __name__ == "__main__":
    main()