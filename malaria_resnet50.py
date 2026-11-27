"""
Classificação de células infectadas por malária (TFDS 'malaria')
Modelo: ResNet50 pré-treinada na ImageNet (transfer learning + fine-tuning)

Dependências:
    pip install tensorflow tensorflow-datasets scikit-learn matplotlib
"""

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ----------------------------------------------------------------------------
# Configurações
# ----------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 128          # as células têm ~130px; 128 é rápido e suficiente
BATCH_SIZE = 64
EPOCHS_HEAD = 5         # treino só da cabeça (backbone congelado)
EPOCHS_FINE = 5         # fine-tuning das últimas camadas
FINE_TUNE_AT = 143      # descongela a partir desta camada (último bloco da ResNet50)
DATA_DIR = "./tfds_data"  # pasta local onde o dataset fica salvo (baixa só na 1ª execução)

tf.keras.utils.set_random_seed(SEED)
AUTOTUNE = tf.data.AUTOTUNE

# ----------------------------------------------------------------------------
# Dados
# O TFDS só traz o split 'train' (27.558 imagens, 2 classes balanceadas):
#   0 = parasitized (infectada) | 1 = uninfected (saudável)
# Divisão determinística 80/10/10 por índice (i % 10), o que garante
# proporção de classes parecida em cada split.
# ----------------------------------------------------------------------------
ds_full, info = tfds.load(
    "malaria",
    split="train",
    as_supervised=True,
    with_info=True,
    data_dir=DATA_DIR,  # salva/reutiliza o dataset nesta pasta
)
class_names = info.features["label"].names
print("Classes:", class_names, "| Total de imagens:", info.splits["train"].num_examples)


def make_split(ds, keep_fn):
    return (
        ds.enumerate()
        .filter(lambda i, _: keep_fn(i % 10))
        .map(lambda _, ex: ex)
    )


def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)  # ainda em [0, 255]; a normalização fica dentro do modelo
    return image, tf.cast(label, tf.float32)


train_ds = make_split(ds_full, lambda r: r < 8)
val_ds = make_split(ds_full, lambda r: tf.equal(r, 8))
test_ds = make_split(ds_full, lambda r: tf.equal(r, 9))

train_ds = (
    train_ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    .cache()
    .shuffle(2000, seed=SEED)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)
val_ds = val_ds.map(preprocess, num_parallel_calls=AUTOTUNE).cache().batch(BATCH_SIZE).prefetch(AUTOTUNE)
test_ds = test_ds.map(preprocess, num_parallel_calls=AUTOTUNE).cache().batch(BATCH_SIZE).prefetch(AUTOTUNE)

# ----------------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------------
data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.25),
        tf.keras.layers.RandomZoom(0.1),
    ],
    name="augmentation",
)

base_model = tf.keras.applications.ResNet50(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
base_model.trainable = False  # fase 1: congela o backbone

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)  # só ativo durante o treino
x = tf.keras.applications.resnet50.preprocess_input(x)
x = base_model(x, training=False)  # mantém BatchNorm em modo de inferência
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.Model(inputs, outputs)

metrics = [
    "accuracy",
    tf.keras.metrics.AUC(name="auc"),
    tf.keras.metrics.Precision(name="precision"),
    tf.keras.metrics.Recall(name="recall"),
]


def compile_model(lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=metrics,
    )


callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
]

# ----------------------------------------------------------------------------
# Fase 1: treina só a cabeça de classificação
# ----------------------------------------------------------------------------
compile_model(1e-3)
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks)

# ----------------------------------------------------------------------------
# Fase 2: fine-tuning das últimas camadas com learning rate baixo
# (camadas BatchNorm continuam congeladas)
# ----------------------------------------------------------------------------
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

compile_model(1e-5)
hist2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD + EPOCHS_FINE,
    initial_epoch=len(hist1.epoch),
    callbacks=callbacks,
)

# ----------------------------------------------------------------------------
# Avaliação no conjunto de teste
# ----------------------------------------------------------------------------
print("\n=== Avaliação no teste ===")
results = model.evaluate(test_ds, return_dict=True)
print(results)

y_true = np.concatenate([y.numpy() for _, y in test_ds]).astype(int)
y_prob = model.predict(test_ds).ravel()
y_pred = (y_prob >= 0.5).astype(int)

print("\n", classification_report(y_true, y_pred, target_names=class_names, digits=4))

cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
plt.title("Matriz de confusão - teste")
plt.savefig("matriz_confusao.png", dpi=150, bbox_inches="tight")

# Curvas de treino
acc = hist1.history["accuracy"] + hist2.history["accuracy"]
val_acc = hist1.history["val_accuracy"] + hist2.history["val_accuracy"]
loss = hist1.history["loss"] + hist2.history["loss"]
val_loss = hist1.history["val_loss"] + hist2.history["val_loss"]

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(acc, label="treino")
ax[0].plot(val_acc, label="validação")
ax[0].set_title("Acurácia")
ax[0].legend()
ax[1].plot(loss, label="treino")
ax[1].plot(val_loss, label="validação")
ax[1].set_title("Loss")
ax[1].legend()
plt.savefig("curvas_treino.png", dpi=150, bbox_inches="tight")

model.save("malaria_resnet50.keras")
print("Modelo salvo em malaria_resnet50.keras")