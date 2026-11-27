# Classificação de células com malária usando ResNet50

Classificador de imagens que identifica se uma célula do sangue está **infectada** (`parasitized`) ou **saudável** (`uninfected`) por malária. O projeto usa **transfer learning** com a **ResNet50** (pré-treinada na ImageNet) e o dataset [`malaria`](https://www.tensorflow.org/datasets/catalog/malaria) do TensorFlow Datasets.

> **Aviso:** este é um projeto acadêmico/educacional. Ele não é um dispositivo médico e não substitui o diagnóstico feito por um profissional de saúde.

## Resultados

Avaliação no conjunto de teste (2.755 imagens nunca vistas durante o treino):

| Métrica  | Valor  |
|----------|--------|
| Acurácia | 0,9452 |
| AUC      | 0,9860 |
| Loss     | 0,1482 |

| Classe        | Precision | Recall | F1     | Suporte |
|---------------|-----------|--------|--------|---------|
| `parasitized` | 0,9688    | 0,9181 | 0,9428 | 1355    |
| `uninfected`  | 0,9245    | 0,9714 | 0,9474 | 1400    |

> Na saída do Keras (`model.evaluate`), `precision` e `recall` se referem à classe positiva do modelo, que é `uninfected` (classe 1). Para a métrica da classe infectada, use o relatório de classificação do scikit-learn.

Os números podem variar um pouco entre execuções (veja [Reprodutibilidade](#reprodutibilidade)).

## Dataset

- **Fonte:** [TensorFlow Datasets - `malaria`](https://www.tensorflow.org/datasets/catalog/malaria)
- **Conteúdo:** 27.558 imagens coloridas de células individuais de esfregaços sanguíneos finos, com duas classes balanceadas (cerca de 13.779 imagens por classe). As imagens têm aproximadamente 130 × 130 pixels, com tamanho variável.
- **Rótulos:** `0 = parasitized` (infectada) e `1 = uninfected` (saudável).
- **Splits:** o TFDS fornece apenas o split `train`. O script cria a divisão **80% treino / 10% validação / 10% teste** de forma determinística, pelo índice da imagem (`i % 10`).
- **Download:** acontece automaticamente na primeira execução (algumas centenas de MB) e fica salvo na pasta `./tfds_data`. Nas execuções seguintes o dataset é reaproveitado, sem novo download.

## Estrutura do repositório

```
.
├── malaria_resnet50.py   # treino + avaliação
├── predict_malaria.py    # predição em imagens novas
├── requirements.txt      # dependências
└── README.md
```

Arquivos gerados pelo treino (não versionados):

```
tfds_data/                # dataset baixado
malaria_resnet50.keras    # modelo treinado
matriz_confusao.png       # matriz de confusão no teste
curvas_treino.png         # curvas de acurácia e loss
```

## Requisitos

- Python 3.9 ou superior (testado com Python 3.10)
- TensorFlow 2.16 ou superior (Keras 3)
- Uma GPU acelera bastante o treino, mas não é obrigatória

## Instalação

```bash
git clone <URL_DO_REPOSITORIO>
cd <NOME_DO_REPOSITORIO>

python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

Para usar GPU NVIDIA no Linux, instale o TensorFlow com os componentes CUDA:

```bash
pip install "tensorflow[and-cuda]"
```

## Como reproduzir

### 1. Treinar e avaliar

```bash
python malaria_resnet50.py
```

O script executa, em ordem:

1. Baixa (ou carrega do disco) o dataset em `./tfds_data`.
2. Divide os dados em treino, validação e teste.
3. Redimensiona as imagens para 128 × 128, com cache, embaralhamento, lotes e prefetch.
4. **Fase 1:** treina só a cabeça de classificação, com a ResNet50 congelada.
5. **Fase 2:** faz o fine-tuning das últimas camadas, com learning rate baixo.
6. Avalia no teste, imprime o relatório de classificação e salva a matriz de confusão, as curvas de treino e o modelo.

### 2. Prever novas imagens

```bash
# uma imagem
python predict_malaria.py celula.png

# várias imagens e/ou pastas
python predict_malaria.py img1.png img2.jpg pasta_de_celulas/

# ajustando o limiar e salvando a visualização
python predict_malaria.py celula.png --threshold 0.6 --save-plot resultado.png
```

Exemplo de saída:

```
celula.png: parasitized (confiança 98.3% | P(uninfected) = 0.0170)
```

| Opção          | Descrição                                                                     | Padrão                   |
|----------------|-------------------------------------------------------------------------------|--------------------------|
| `--model`      | Caminho do modelo treinado                                                    | `malaria_resnet50.keras` |
| `--threshold`  | Limiar para classificar como `uninfected`                                     | `0.5`                    |
| `--save-plot`  | Salva a grade de visualização neste arquivo                                   | —                        |
| `--no-plot`    | Não abre a janela de visualização                                             | —                        |
| `--max-plot`   | Máximo de imagens na visualização                                             | `16`                     |

A saída do modelo é a probabilidade da classe `uninfected`. Aumentar o limiar torna o modelo mais exigente para dizer "saudável", o que tende a aumentar o recall de células infectadas, ao custo de mais falsos alarmes.

## Configurações principais

Ficam no início de `malaria_resnet50.py`:

| Parâmetro      | Valor        | O que faz                                              |
|----------------|--------------|--------------------------------------------------------|
| `SEED`         | `42`         | Semente aleatória                                      |
| `IMG_SIZE`     | `128`        | Resolução de entrada (px)                              |
| `BATCH_SIZE`   | `64`         | Imagens por lote                                       |
| `EPOCHS_HEAD`  | `5`          | Épocas da fase 1 (backbone congelado)                  |
| `EPOCHS_FINE`  | `5`          | Épocas da fase 2 (fine-tuning)                         |
| `FINE_TUNE_AT` | `143`        | Camada da ResNet50 a partir da qual há fine-tuning     |
| `DATA_DIR`     | `./tfds_data`| Pasta local do dataset                                 |

Outros valores usados no código:

- **Otimizador e loss:** Adam e `binary_crossentropy`.
- **Learning rate:** `1e-3` na fase 1 e `1e-5` na fase 2.
- **Data augmentation (só no treino):** flip horizontal e vertical, rotação (fator 0,25) e zoom (0,1).
- **Regularização:** Dropout de 0,3 antes da camada de saída.
- **Callbacks:** `EarlyStopping` (paciência 3, restaura os melhores pesos) e `ReduceLROnPlateau` (fator 0,5, paciência 1).
- **BatchNorm:** as camadas `BatchNormalization` ficam congeladas também no fine-tuning.

> Se alterar `IMG_SIZE` no treino, altere também em `predict_malaria.py`.

## Arquitetura

```
Entrada (128x128x3, valores 0-255)
  -> Data augmentation (ativo só no treino)
  -> resnet50.preprocess_input
  -> ResNet50 (ImageNet, sem a camada de classificação final)
  -> GlobalAveragePooling2D
  -> Dropout(0.3)
  -> Dense(1, sigmoid)   # P(uninfected)
```

A normalização está dentro do modelo. Por isso, o script de predição recebe imagens com pixels de 0 a 255 e não faz nenhum pré-processamento extra além do redimensionamento.

## Reprodutibilidade

- A semente (`SEED = 42`) é fixada com `tf.keras.utils.set_random_seed`, e a divisão dos dados é determinística.
- Mesmo assim, os resultados **podem variar levemente** entre execuções e máquinas, por causa de operações não determinísticas em GPU, do data augmentation aleatório e de diferenças entre versões das bibliotecas.
- Para comparar mudanças de forma confiável, repita o treino com sementes diferentes e reporte a média e o desvio padrão.

## Problemas comuns

- **`_tkinter.TclError: not enough free memory for image buffer` ao rodar a predição:** a visualização ficou grande demais. Use `--max-plot` com um valor menor, `--no-plot`, ou rode com o backend sem janela: `MPLBACKEND=Agg python predict_malaria.py ...`.
- **Erro ao baixar o dataset:** verifique a conexão. Se o download for interrompido, apague a pasta `tfds_data/` e rode novamente.
- **Falta de memória (GPU/RAM):** reduza `BATCH_SIZE` (por exemplo, para 32).
- **Erro ao carregar o modelo `.keras`:** use a mesma versão major do TensorFlow/Keras com a qual o modelo foi treinado.

## Limitações

- O dataset tem várias células por paciente e a divisão é feita **por imagem, não por paciente**. Se células do mesmo paciente caírem em treino e teste, o resultado pode ficar um pouco otimista. O TFDS não informa o paciente de cada imagem.
- Todas as imagens vêm de uma única fonte (mesmo tipo de equipamento e coloração). O desempenho em imagens de outros laboratórios pode ser pior.
- Os resultados reportados vêm de uma única execução.
- O modelo classifica células individuais, e não faz o diagnóstico de um paciente.

## Ideias de melhoria

- Escolher o limiar de decisão com a curva ROC/precision-recall na validação, priorizando o recall da classe infectada.
- Aumentar a resolução (por exemplo, 224 × 224) e liberar mais camadas no fine-tuning.
- Comparar com outras arquiteturas de classificação (DenseNet, VGG, Vision Transformer).
- Validar em imagens de outras fontes.

## Sugestão de `.gitignore`

```
.venv/
tfds_data/
*.keras
__pycache__/
```

## Referências

- Dataset: [TensorFlow Datasets - malaria](https://www.tensorflow.org/datasets/catalog/malaria). Consulte a página para a citação oficial dos autores do dataset.
- He, K. et al. *Deep Residual Learning for Image Recognition* (ResNet), CVPR 2016.
- [Keras Applications - ResNet50](https://keras.io/api/applications/resnet/)
