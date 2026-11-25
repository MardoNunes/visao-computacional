"""Treinamento em CPU, avaliação final e gráficos didáticos."""

# Hiperparâmetros: modifique aqui antes de iniciar um novo experimento.
RESOLUCAO = 64
BATCH_SIZE = 64
EPOCAS = 10
LEARNING_RATE = 0.001
SEED = 42
LIMIAR = 0.5

import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "results" / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")  # Permite salvar PNGs mesmo em um terminal sem interface gráfica.
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

from dataset import carregar_dados
from model import construir_modelo

RAIZ = Path(__file__).resolve().parent


def avaliar_modelo(modelo, teste):
    """Avalia uma única passagem pelo teste, mantendo rótulos e scores alinhados."""
    rotulos_reais, scores = [], []
    for imagens, rotulos in teste:
        # training=False desativa Dropout. Apenas rótulos e scores ficam em RAM.
        rotulos_reais.extend(rotulos.numpy().ravel())
        scores.extend(modelo(imagens, training=False).numpy().ravel())
    predicoes = (np.asarray(scores) >= LIMIAR).astype(np.int32)
    # pos_label=1 explicita que infectada é a classe positiva. zero_division=0
    # evita erros quando um treino muito curto não prediz nenhuma positiva.
    metricas = {
        "Acurácia": accuracy_score(rotulos_reais, predicoes),
        "Precisão": precision_score(rotulos_reais, predicoes, pos_label=1, zero_division=0),
        "Recall": recall_score(rotulos_reais, predicoes, pos_label=1, zero_division=0),
        "F1-score": f1_score(rotulos_reais, predicoes, pos_label=1, zero_division=0),
    }
    matriz = confusion_matrix(rotulos_reais, predicoes, labels=[0, 1])
    return metricas, matriz


def salvar_graficos(historico, matriz, destino):
    """Salva curvas por época e matriz de confusão em PNG de 300 DPI."""
    epocas = range(1, len(historico["loss"]) + 1)
    for chave, titulo, arquivo in (("accuracy", "Acurácia", "acuracia.png"),
                                   ("loss", "Loss (entropia cruzada)", "loss.png")):
        figura, eixo = plt.subplots()
        eixo.plot(epocas, historico[chave], marker="o", label="Treinamento")
        eixo.plot(epocas, historico[f"val_{chave}"], marker="o", label="Validação")
        eixo.set(xlabel="Época", ylabel=titulo, title=titulo, xticks=list(epocas))
        eixo.legend()
        figura.tight_layout()
        figura.savefig(destino / arquivo, dpi=300)
        plt.close(figura)
    figura, eixo = plt.subplots()
    ConfusionMatrixDisplay(matriz, display_labels=["Não infectada", "Infectada"]).plot(
        ax=eixo, cmap="Blues", colorbar=False, values_format="d")
    eixo.set(xlabel="Classe predita", ylabel="Classe real", title="Matriz de confusão — teste")
    figura.tight_layout()
    figura.savefig(destino / "matriz_confusao.png", dpi=300)
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--rapido", action="store_true", help="256/128/128 imagens e 2 épocas")
    modo.add_argument("--completo", action="store_true", help="Todas as imagens e até 10 épocas")
    argumentos = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")
    # Define as seeds do Python, NumPy e TensorFlow. Operações determinísticas
    # ajudam a repetir o experimento no mesmo ambiente; não fixamos threads.
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    epocas = 2 if argumentos.rapido else EPOCAS
    # Separar os artefatos rápidos evita substituir um futuro modelo completo.
    sufixo = "rapido" if argumentos.rapido else ""
    pasta_modelos = RAIZ / "models" / sufixo
    pasta_resultados = RAIZ / "results" / sufixo
    pasta_modelos.mkdir(parents=True, exist_ok=True)
    pasta_resultados.mkdir(parents=True, exist_ok=True)
    treino, validacao, teste, resumo = carregar_dados(
        RESOLUCAO, BATCH_SIZE, SEED, argumentos.rapido)
    modelo = construir_modelo(RESOLUCAO, LEARNING_RATE)
    modelo.summary()
    parada = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True)
    # Somente validação escolhe os melhores pesos. O teste fica fora de fit().
    inicio = perf_counter()
    historico = modelo.fit(treino, validation_data=validacao, epochs=epocas,
                          callbacks=[parada], verbose=2)
    tempo = perf_counter() - inicio
    modelo.save(pasta_modelos / "malaria_alexnet.keras")
    metricas, matriz = avaliar_modelo(modelo, teste)
    salvar_graficos(historico.history, matriz, pasta_resultados)
    texto = (f"Modo: {'rápido (somente validação funcional)' if argumentos.rapido else 'completo'}\n"
             f"TensorFlow: {tf.__version__}; CPU\n{resumo}\n"
             f"Resolução: {RESOLUCAO}; batch: {BATCH_SIZE}; learning rate: {LEARNING_RATE}\n"
             f"Épocas executadas: {len(historico.history['loss'])}; limiar: {LIMIAR}\n"
             f"Tempo de treinamento (somente fit): {tempo:.2f} segundos\n")
    texto += "\n".join(f"{nome}: {valor:.6f}" for nome, valor in metricas.items())
    texto += f"\nMatriz: linhas=reais, colunas=preditas; ordem=[0, 1]\n{matriz}\n"
    texto += "\nHistórico (época, accuracy, loss, val_accuracy, val_loss):\n"
    for indice in range(len(historico.history["loss"])):
        texto += f"{indice + 1}: " + ", ".join(
            f"{historico.history[chave][indice]:.6f}"
            for chave in ("accuracy", "loss", "val_accuracy", "val_loss")) + "\n"
    (pasta_resultados / "metricas.txt").write_text(texto, encoding="utf-8")
    print(texto)
    print(f"Modelo: {pasta_modelos / 'malaria_alexnet.keras'}")


if __name__ == "__main__":
    main()
