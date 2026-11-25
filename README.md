# Classificador de células sanguíneas — malária

Projeto acadêmico de classificação binária de imagens de células, com uma AlexNet simplificada treinada do zero em CPU. O código é comentado em português e usa funções simples. É um experimento educacional **não validado para diagnóstico médico**. O score da rede não é uma probabilidade clínica validada.

## Ambiente e instalação

Ambiente verificado: Linux x86_64, Python 3.10.12, Intel Core i7-14700 (20 núcleos, 28 processadores lógicos) e aproximadamente 30 GiB de RAM. O [TensorFlow CPU 2.20.0](https://pypi.org/project/tensorflow-cpu/2.20.0/) oferece suporte ao Python 3.10. Este projeto fixa as versões das dependências diretas no `requirements.txt`; dependências transitivas são resolvidas pelo pip.

Execute no diretório deste projeto (os arquivos foram criados diretamente aqui, sem outra pasta `malaria-classifier/`):

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

O ambiente virtual e as dependências já foram preparados nesta máquina. Nas próximas sessões, basta ativar `.venv`. Não são usados Docker, CUDA ou cuDNN. O pacote `tensorflow-cpu` e a desativação de dispositivos GPU garantem execução em CPU. Usamos Keras por `tf.keras`. TensorFlow administra suas threads automaticamente, e `tf.data.AUTOTUNE` controla a preparação dos batches, sem alterações no sistema operacional.

## Organização

```text
data/             Dados originais e arquivos preparados pelo TFDS
models/           Modelo completo; rapido/ contém o modelo do teste funcional
results/          Gráficos e métricas; rapido/ contém os resultados do teste funcional
dataset.py        Download, divisão e pré-processamento
model.py          Construção e compilação da rede
train.py          Treinamento, avaliação e arquivos de resultados
predict.py        Classificação de uma imagem
requirements.txt  Dependências diretas com versões fixas
.gitignore        Exclui ambiente, dados e artefatos gerados do Git
README.md         Este guia
```

## Dataset e divisão

Usamos exclusivamente o [Malaria do TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/malaria?hl=pt-br), versão 1.0.0: 27.558 imagens RGB, sendo 13.779 parasitadas e 13.779 não infectadas. O TFDS fornece originalmente um único conjunto chamado `train`. O primeiro uso baixa o arquivo oficial (cerca de 337 MiB) e prepara os dados em `data/`; reserve espaço adicional para extração e arquivos preparados. Execuções seguintes reutilizam os dados, sem novo download. Mesmo o modo rápido precisa preparar o dataset completo na primeira execução.

Os nomes e índices são lidos de `info.features['label']`. A conversão define **0 = não infectada** e **1 = infectada**, independentemente da ordem original. A distribuição por classe de cada partição é impressa e salva em `metricas.txt`.

Uma permutação dos índices com NumPy e seed 42 define três conjuntos disjuntos:

| Conjunto | Proporção aproximada | Imagens |
| --- | --- | --- |
| Treinamento | 70% | 19.290 |
| Validação | 15% | 4.133 |
| Teste | 15% | 4.135 |

As contagens inteiras usam truncamento para treino/validação e deixam o restante no teste. A divisão aleatória não é estratificada. Somente índices e rótulos são mantidos integralmente na RAM. As imagens são lidas gradualmente; não há cache de imagens ou de características. Um filtro por índice seleciona cada conjunto antes de decodificar as imagens. Isso limita memória, mas exige percorrer os registros em disco.

**Limitação metodológica:** a divisão é por imagens, não por pacientes. Células de um mesmo paciente podem aparecer em conjuntos diferentes, levando a resultados otimistas. Este experimento não demonstra generalização para pacientes inéditos.

## Pré-processamento

Cada imagem permanece RGB, é convertida para `float32`, redimensionada por interpolação bilinear para 64 × 64 e dividida por 255. O tensor resultante possui formato `[64, 64, 3]` e valores em `[0, 1]`. O mesmo procedimento é reutilizado na predição.

`map` aplica as transformações com AUTOTUNE. Apenas treinamento usa `shuffle`, com buffer de 1024 imagens e seed fixa; a ordem muda entre épocas de maneira reprodutível. Validação e teste mantêm a ordem. `batch(64)` produz entradas `[batch, 64, 64, 3]` e rótulos `[batch, 1]`, preservando também o último batch incompleto. `prefetch(AUTOTUNE)` sobrepõe preparação e treinamento. Não há Data Augmentation.

## AlexNet e a adaptação

A [AlexNet original, de Krizhevsky, Sutskever e Hinton (2012)](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) classificava imagens do ImageNet em 1000 classes. Tinha cinco camadas convolucionais e três totalmente conectadas, aproximadamente 60 milhões de parâmetros, ReLU, Max Pooling e Dropout, com treinamento em GPUs.

Esta adaptação conserva cinco convoluções, mas reduz a resolução, os filtros e as camadas densas para diminuir o custo em CPU. Omite a normalização de resposta local e a organização em duas GPUs da original. A saída Softmax de 1000 classes é substituída por uma saída Sigmoid binária. Não utiliza pesos pré-treinados, Transfer Learning, Fine-tuning ou Feature Cache.

| Camada | Configuração | Saída por imagem |
| --- | --- | --- |
| Entrada | RGB | 64 × 64 × 3 |
| Conv2D | 32 filtros, 5 × 5, same, ReLU | 64 × 64 × 32 |
| MaxPooling2D | 2 × 2 | 32 × 32 × 32 |
| Conv2D | 64 filtros, 3 × 3, same, ReLU | 32 × 32 × 64 |
| MaxPooling2D | 2 × 2 | 16 × 16 × 64 |
| Conv2D | 128 filtros, 3 × 3, same, ReLU | 16 × 16 × 128 |
| Conv2D | 128 filtros, 3 × 3, same, ReLU | 16 × 16 × 128 |
| Conv2D | 64 filtros, 3 × 3, same, ReLU | 16 × 16 × 64 |
| MaxPooling2D | 2 × 2 | 8 × 8 × 64 |
| Flatten | Reorganiza em vetor | 4096 |
| Dense | 128, ReLU | 128 |
| Dropout | Taxa 0,3 | 128 |
| Dense | 1, Sigmoid | 1 |

`model.summary()` imprime as dimensões e parâmetros antes do treinamento: 840.705 parâmetros para a entrada 64 × 64. Os comentários de `model.py` explicam cada conceito.

## Treinamento

Teste funcional de baixo custo, com **256 imagens de treino, 128 de validação, 128 de teste e 2 épocas**:

```bash
source .venv/bin/activate
python train.py --rapido
```

As pequenas amostras pertencem às mesmas partições disjuntas do modo completo. Seus resultados verificam o funcionamento do código, não a qualidade do classificador. Artefatos: `models/rapido/malaria_alexnet.keras` e `results/rapido/`.

Quando decidir executar o treinamento completo:

```bash
python train.py --completo
```

O argumento de modo é obrigatório para evitar iniciar o treino completo por engano. O treinamento completo não é executado automaticamente durante a implementação. Ele salva `models/malaria_alexnet.keras` e os resultados diretamente em `results/`. Reexecutar um modo substitui os artefatos anteriores daquele modo.

Altere as constantes no início de `train.py`: `RESOLUCAO=64`, `BATCH_SIZE=64`, `EPOCAS=10`, `LEARNING_RATE=0.001`, `SEED=42`. O modo rápido sempre usa 2 épocas. A resolução deve permitir os três poolings (pelo menos 8 pixels). Usamos Adam, BinaryCrossentropy e BinaryAccuracy. O limiar inicial é 0,5.

`model.fit()` imprime loss e acurácia de treino/validação em cada época. `EarlyStopping` monitora `val_loss`, espera 3 épocas sem melhora e restaura os melhores pesos ao final. O tempo registrado mede somente `fit`, excluindo download, preparação e avaliação. A seed é definida para Python, NumPy e TensorFlow; operações determinísticas são habilitadas, sem ajuste manual de threads. Reprodutibilidade numérica entre máquinas ou versões diferentes não é garantida.

## Avaliação e interpretação

O conjunto de teste é usado somente após o treinamento, com os pesos selecionados pela validação. Não o use para escolher hiperparâmetros ou modelos. As métricas são calculadas com Scikit-learn; classe positiva = infectada e classificação positiva quando score ≥ 0,5.

- **Acurácia:** proporção de todas as imagens classificadas corretamente.
- **Precisão:** entre as classificadas como infectadas, fração realmente infectada.
- **Recall:** entre as realmente infectadas, fração detectada pela rede.
- **F1-score:** média harmônica entre precisão e recall.
- **Matriz de confusão:** linhas são classes reais e colunas são preditas, na ordem `[não infectada, infectada]`; posições representam `[[VN, FP], [FN, VP]]`.

Quando não há predições positivas, a precisão é registrada como zero (`zero_division=0`), convenção útil no teste curto. As métricas ficam entre 0 e 1 e não são porcentagens no arquivo.

Arquivos gerados em `results/` (ou `results/rapido/`):

- `acuracia.png`: treinamento e validação por época, 300 DPI.
- `loss.png`: treinamento e validação por época, 300 DPI.
- `matriz_confusao.png`: avaliação do teste, 300 DPI.
- `metricas.txt`: modo, contagens, parâmetros, métricas, histórico e tempo real de treinamento.

Loss menor indica melhor ajuste ao objetivo de treinamento; acurácia maior indica mais acertos. Melhorar no treino enquanto piora na validação pode indicar sobreajuste. Os valores impressos por época correspondem àqueles pesos; a avaliação final usa os melhores pesos restaurados.

## Predição de uma imagem

Após o treinamento completo:

```bash
python predict.py celula.png
```

Para verificar o modelo rápido:

```bash
python predict.py celula.png --modelo models/rapido/malaria_alexnet.keras
```

O script carrega o modelo, abre a imagem com Pillow, converte para RGB, lê a resolução do modelo salvo, aplica o mesmo pré-processamento e imprime a classificação e o score para infectada. Forneça uma imagem de célula individual, compatível com as usadas no treinamento. Um modelo treinado no modo rápido serve apenas para verificar essa execução.

## Validação executada nesta implementação

O teste rápido foi executado com sucesso em CPU, com 2 épocas e 3,09 segundos medidos em `fit` (esse tempo varia entre execuções). O conjunto reduzido de teste teve acurácia 0,484375, precisão 0,484375, recall 1,0 e F1 0,652632. A matriz foi `[[0, 66], [0, 62]]`: todas as imagens foram classificadas como infectadas. Portanto, o fluxo funciona, mas esse modelo curto não demonstrou capacidade útil de discriminar as classes. Nenhum treinamento completo foi executado.

Foram verificados: dependências com `pip check`, sintaxe dos quatro scripts, execução de treinamento/avaliação, carregamento do modelo salvo, dimensões de entrada/saída, quantidade de parâmetros, normalização e PNGs com 300 DPI. A predição também foi executada com uma imagem real do dataset, exportada para `results/rapido/celula_exemplo.png`:

```bash
python predict.py results/rapido/celula_exemplo.png --modelo models/rapido/malaria_alexnet.keras
```

Consulte `results/rapido/metricas.txt` para as contagens por classe e resultados registrados, e `results/validacao_execucao.log` para a saída desta execução.
