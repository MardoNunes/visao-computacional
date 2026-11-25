"""Download, divisão por imagens e pré-processamento sem guardar imagens em RAM."""

from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

DIRETORIO_DADOS = Path(__file__).resolve().parent / "data"


def preprocessar_imagem(imagem, resolucao):
    """Recebe RGB uint8 [altura, largura, 3]; retorna float32 [resolução, resolução, 3]."""
    # float32 é o tipo usado pelos pesos da rede. O resize bilinear interpola
    # pixels vizinhos para que todas as imagens possam compor o mesmo batch.
    imagem = tf.cast(imagem, tf.float32)
    imagem = tf.image.resize(imagem, (resolucao, resolucao), method="bilinear")
    # O resize mantém a escala 0..255; dividir por 255 coloca a entrada em 0..1,
    # evitando magnitudes desnecessariamente grandes durante a otimização.
    return imagem / 255.0


def preparar_conjunto(conjunto, indice_infectada, resolucao, batch_size, seed, treinamento):
    """Transforma exemplos individuais em batches (imagens, rótulos binários)."""
    def preprocessar(imagem, rotulo):
        imagem = preprocessar_imagem(imagem, resolucao)
        # A ordem original das classes vem dos metadados, nunca de uma suposição.
        # [1] por exemplo resulta em rótulos [batch, 1], iguais à saída Sigmoid.
        rotulo = tf.reshape(tf.cast(rotulo == indice_infectada, tf.float32), (1,))
        return imagem, rotulo

    # AUTOTUNE permite ao TensorFlow escolher o paralelismo, sem ajustar threads.
    conjunto = conjunto.map(preprocessar, num_parallel_calls=tf.data.AUTOTUNE)
    if treinamento:
        # Apenas o treino muda de ordem a cada época. O buffer limitado armazena
        # até 1024 imagens pequenas, e não todas as imagens originais.
        conjunto = conjunto.shuffle(1024, seed=seed, reshuffle_each_iteration=True)
    # O último batch pode ter menos exemplos: nenhuma imagem é descartada.
    conjunto = conjunto.batch(batch_size)
    # Enquanto a CPU treina um batch, o pipeline prepara os próximos.
    return conjunto.prefetch(tf.data.AUTOTUNE)


def carregar_dados(resolucao=64, batch_size=64, seed=42, rapido=False):
    """Retorna treino, validação, teste e texto com contagens e mapeamento de classes."""
    construtor = tfds.builder("malaria:1.0.0", data_dir=str(DIRETORIO_DADOS))
    # O TFDS reutiliza os arquivos preparados em data/ nas próximas execuções.
    construtor.download_and_prepare()
    classes = construtor.info.features["label"]
    nomes = list(classes.names)
    indice_infectada = nomes.index("parasitized")
    indice_nao_infectada = nomes.index("uninfected")

    # Lemos somente os rótulos para contar as classes; SkipDecoding evita
    # decodificar as imagens nesta passagem. São apenas 27.558 inteiros na RAM.
    configuracao = tfds.ReadConfig(shuffle_seed=seed, try_autocache=False)
    dados_rotulos = construtor.as_dataset(
        split="train", as_supervised=True, shuffle_files=False,
        decoders={"image": tfds.decode.SkipDecoding()}, read_config=configuracao,
    )
    rotulos = np.fromiter(
        dados_rotulos.map(lambda imagem, rotulo: rotulo).as_numpy_iterator(),
        dtype=np.int64,
    )
    total = len(rotulos)
    # Sorteamos os ÍNDICES, não as imagens. A seed fixa torna a partição estável.
    # Cada índice pertence a exatamente um conjunto: não há sobreposição.
    indices = np.random.default_rng(seed).permutation(total)
    fim_treino = int(0.70 * total)
    fim_validacao = fim_treino + int(0.15 * total)
    particoes = np.split(indices, [fim_treino, fim_validacao])
    atribuicoes = np.full(total, -1, dtype=np.int32)
    linhas = [f"Classes originais do TFDS: {dict(enumerate(nomes))}",
              f"Conversão: {indice_nao_infectada} → 0 (não infectada); "
              f"{indice_infectada} → 1 (infectada)",
              f"Dataset: malaria:{construtor.info.version}; seed: {seed}",
              "Divisão por imagens, não por pacientes; não estratificada."]
    limites = (256, 128, 128)
    for numero, (nome, particao) in enumerate(zip(("treino", "validação", "teste"), particoes)):
        contagens = np.bincount(rotulos[particao], minlength=2)
        linhas.append(f"{nome} completo: {len(particao)} imagens; "
                      f"não infectadas={contagens[indice_nao_infectada]}, "
                      f"infectadas={contagens[indice_infectada]}")
        if rapido:
            particao = particao[:limites[numero]]
            contagens = np.bincount(rotulos[particao], minlength=2)
            linhas.append(f"{nome} rápido: {len(particao)} imagens; "
                          f"não infectadas={contagens[indice_nao_infectada]}, "
                          f"infectadas={contagens[indice_infectada]}")
        atribuicoes[particao] = numero

    # A tabela contém apenas inteiros. O filtro seleciona cada partição durante
    # a leitura sequencial; imagens são decodificadas somente após o filtro.
    tabela = tf.constant(atribuicoes)
    conjuntos = []
    for numero in range(3):
        selecionado = dados_rotulos.enumerate().filter(
            lambda indice, exemplo, numero=numero: tf.gather(tabela, indice) == numero
        ).map(lambda indice, exemplo: (tf.io.decode_image(
            exemplo[0], channels=3, expand_animations=False), exemplo[1]),
            num_parallel_calls=tf.data.AUTOTUNE)
        quantidade = int(np.sum(atribuicoes == numero))
        # filter perde a cardinalidade conhecida; restaurá-la permite ao Keras
        # mostrar o progresso correto de batches em cada época.
        selecionado = selecionado.apply(tf.data.experimental.assert_cardinality(quantidade))
        conjuntos.append(preparar_conjunto(
            selecionado, indice_infectada, resolucao, batch_size, seed, numero == 0
        ))
    resumo = "\n".join(linhas)
    print(resumo, flush=True)
    return *conjuntos, resumo
