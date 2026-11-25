"""AlexNet adaptada para reduzir o custo computacional em CPU."""

from tensorflow import keras


def construir_modelo(resolucao=64, learning_rate=0.001):
    """Retorna uma rede compilada: entrada [batch, resolução, resolução, 3], saída [batch, 1]."""
    # Convoluções aprendem padrões locais como bordas, formas e texturas.
    # Cada filtro produz um mapa de características; kernel é a janela espacial
    # (5×5 ou 3×3) de pesos que percorre a imagem. padding='same' adiciona bordas
    # para manter altura e largura com stride=1. ReLU calcula max(0, x),
    # introduzindo a não linearidade necessária para aprender padrões complexos.
    # Esta é uma adaptação simplificada, não uma reprodução da AlexNet original.
    modelo = keras.Sequential([
        keras.layers.Input(shape=(resolucao, resolucao, 3)),
        keras.layers.Conv2D(32, (5, 5), padding="same", activation="relu"),
        # Max Pooling guarda o maior valor de cada janela 2×2. Reduz as dimensões
        # espaciais pela metade e o trabalho das próximas camadas.
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        # Flatten reorganiza [8, 8, 64] em 4096 valores (para entrada 64×64),
        # preservando os valores para as camadas totalmente conectadas.
        keras.layers.Flatten(),
        # Dense combina todas as entradas por pesos aprendidos e um viés.
        keras.layers.Dense(128, activation="relu"),
        # Durante o treino, desativa aleatoriamente 30% das ativações para reduzir
        # dependência de neurônios específicos. Na predição, não desativa nada.
        keras.layers.Dropout(0.3),
        # Sigmoid limita a saída a [0,1], adequada à classificação binária.
        # Valores >= 0.5 significam infectada; o score não é probabilidade clínica.
        keras.layers.Dense(1, activation="sigmoid"),
    ], name="alexnet_simplificada")
    # Todos os pesos começam aleatórios; nenhum modelo pré-treinado é carregado.
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5)],
    )
    return modelo
