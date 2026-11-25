"""Classifica uma imagem RGB com o modelo treinado, exclusivamente em CPU."""

import argparse
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from dataset import preprocessar_imagem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagem", type=Path, help="Caminho da imagem de uma célula")
    parser.add_argument("--modelo", type=Path, default=Path(__file__).resolve().parent /
                        "models" / "malaria_alexnet.keras")
    argumentos = parser.parse_args()
    if not argumentos.modelo.is_file():
        parser.error(f"Modelo não encontrado: {argumentos.modelo}. Execute o treinamento primeiro.")
    tf.config.set_visible_devices([], "GPU")
    modelo = tf.keras.models.load_model(argumentos.modelo, compile=False)
    # A resolução vem do arquivo salvo, mesmo se RESOLUCAO mudar posteriormente.
    resolucao = modelo.input_shape[1]
    try:
        with Image.open(argumentos.imagem) as imagem:
            pixels = np.asarray(imagem.convert("RGB"))
    except (OSError, UnidentifiedImageError) as erro:
        parser.error(f"Não foi possível abrir a imagem: {erro}")
    # Reutilizamos o MESMO resize bilinear do treinamento para evitar diferenças
    # entre a interpolação do Pillow e a do TensorFlow.
    entrada = preprocessar_imagem(pixels, resolucao)
    entrada = tf.expand_dims(entrada, axis=0)  # [64,64,3] → [1,64,64,3].
    score = float(modelo.predict(entrada, verbose=0)[0, 0])
    classificacao = "infectada" if score >= 0.5 else "não infectada"
    print(f"Classificação: {classificacao}")
    print(f"Score do modelo para a classe infectada: {score:.6f} (limiar: 0.5)")
    print("Score experimental; não é uma probabilidade clínica validada.")


if __name__ == "__main__":
    main()
