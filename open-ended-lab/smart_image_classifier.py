# Smart Image Classifier | Muhammad Zain | FA-23-BSCS-530 | Section L
from IPython.display import display

# %% Environment
import importlib.util
import subprocess
import sys

packages = {"cv2": "opencv-python-headless", "skimage": "scikit-image",
            "sklearn": "scikit-learn"}
missing = [p for m, p in packages.items() if importlib.util.find_spec(m) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("Python", sys.version.split()[0])

# %% Shared functions
import random
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.datasets import cifar10

SEED = 530
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
plt.rcParams.update({"figure.figsize": (9, 5), "axes.titlesize": 12, "axes.labelsize": 10})
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer"]

def select_balanced_subset(images, labels, per_class, seed):
    labels = labels.reshape(-1)
    rng = np.random.default_rng(seed)
    selected_images = []
    selected_labels = []
    for new_label, original_label in enumerate(range(5)):
        candidates = np.flatnonzero(labels == original_label)
        chosen = rng.choice(candidates, size=per_class, replace=False)
        selected_images.append(images[chosen])
        selected_labels.append(np.full(per_class, new_label, dtype=np.int64))
    selected_images = np.concatenate(selected_images, axis=0)
    selected_labels = np.concatenate(selected_labels, axis=0)
    order = rng.permutation(len(selected_labels))
    return selected_images[order], selected_labels[order]

def plot_history(history, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(range(1, len(history.epoch) + 1), history.history["accuracy"], marker="o", label="Training")
    axes[0].plot(range(1, len(history.epoch) + 1), history.history["val_accuracy"], marker="o", label="Validation")
    axes[0].set_title(f"{title}: accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(range(1, len(history.epoch) + 1), history.history["loss"], marker="o", label="Training")
    axes[1].plot(range(1, len(history.epoch) + 1), history.history["val_loss"], marker="o", label="Validation")
    axes[1].set_title(f"{title}: loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse categorical cross-entropy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def build_small_cnn(augmentation=False):
    layers = [tf.keras.layers.Input(shape=(32, 32, 3))]
    if augmentation:
        layers.extend([
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.08, seed=SEED + 1)
        ])
    layers.extend([
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=2),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(5, activation="softmax")
    ])
    model = tf.keras.Sequential(layers)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

print("TensorFlow", tf.__version__, "•", "GPU" if tf.config.list_physical_devices("GPU") else "CPU")

# %% Task 1 — Data preparation and image processing (3 marks)
(x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = cifar10.load_data()
x_train, y_train = select_balanced_subset(x_train_raw, y_train_raw, 1000, SEED)
x_test, y_test = select_balanced_subset(x_test_raw, y_test_raw, 200, SEED + 1)
x_train_float = x_train.astype("float32") / 255.0
x_test_float = x_test.astype("float32") / 255.0
train_counts = pd.Series(y_train).value_counts().sort_index()
print("Training:", x_train.shape, "Test:", x_test.shape)
print("Training per class:", dict(zip(CLASS_NAMES, train_counts.tolist())))
print("Test per class:", dict(zip(CLASS_NAMES, pd.Series(y_test).value_counts().sort_index().tolist())))

fig, axes = plt.subplots(2, 5, figsize=(13, 6))
for class_id, class_name in enumerate(CLASS_NAMES):
    class_indices = np.flatnonzero(y_train == class_id)[:2]
    for row, image_index in enumerate(class_indices):
        axes[row, class_id].imshow(x_train[image_index])
        axes[row, class_id].set_title(class_name)
        axes[row, class_id].axis("off")
fig.suptitle("CIFAR-10 Training Samples: Two Images per Class")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
plt.bar(CLASS_NAMES, train_counts.to_numpy(), color="steelblue", label="Training")
plt.title("Training Class Counts")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(3, 4, figsize=(13, 9))
for row in range(3):
    image_index = np.flatnonzero(y_train == row)[0]
    image = x_train[image_index]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 75, 150)
    views = [image, gray, blurred, edges]
    titles = ["Original RGB", "Grayscale", "Gaussian Blur", "Canny Edges"]
    for column, (view, title) in enumerate(zip(views, titles)):
        axes[row, column].imshow(view, cmap=None if column == 0 else "gray")
        axes[row, column].set_title(f"{CLASS_NAMES[row]}: {title}")
        axes[row, column].axis("off")
fig.suptitle("OpenCV Processing Views for Three Images")
plt.tight_layout()
plt.show()

# %% Task 2 — HOG + SVM classifier (4 marks)
hog_features, hog_visualization = hog(
    cv2.cvtColor(x_train[0], cv2.COLOR_RGB2GRAY),
    orientations=9,
    pixels_per_cell=(4, 4),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    visualize=True,
    feature_vector=True
)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].imshow(x_train[0])
axes[0].set_title(f"Original: {CLASS_NAMES[y_train[0]]}")
axes[1].imshow(hog_visualization, cmap="gray")
axes[1].set_title("HOG Feature Visualization")
for axis in axes:
    axis.axis("off")
plt.tight_layout()
plt.show()
print("HOG descriptor length:", hog_features.size)

def extract_hog_features(images):
    rows = []
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        rows.append(hog(gray, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2-Hys", visualize=False, feature_vector=True))
    return np.asarray(rows, dtype=np.float32)

x_train_hog = extract_hog_features(x_train[:4000])
x_test_hog = extract_hog_features(x_test)
hog_svm = make_pipeline(StandardScaler(), LinearSVC(C=1.0, random_state=SEED, max_iter=5000))
svm_start = time.perf_counter()
hog_svm.fit(x_train_hog, y_train[:4000])
svm_train_seconds = time.perf_counter() - svm_start
svm_predictions = hog_svm.predict(x_test_hog)
svm_accuracy = accuracy_score(y_test, svm_predictions)
print(f"HOG + Linear SVM test accuracy: {svm_accuracy:.4f}")
print(f"Scaler and SVM fit time: {svm_train_seconds:.2f} seconds")

# %% Task 3 — Small CNN in Keras (3 marks)
tf.keras.utils.set_random_seed(SEED)
custom_cnn = build_small_cnn(augmentation=False)
initial_weights = custom_cnn.get_weights()
custom_cnn.summary()
cnn_start = time.perf_counter()
cnn_history = custom_cnn.fit(x_train_float, y_train, epochs=5, batch_size=64, validation_split=0.2, shuffle=True, verbose=2)
cnn_train_seconds = time.perf_counter() - cnn_start
cnn_probabilities = custom_cnn.predict(x_test_float, batch_size=128, verbose=0)
cnn_predictions = np.argmax(cnn_probabilities, axis=1)
cnn_accuracy = accuracy_score(y_test, cnn_predictions)
print(f"Custom CNN test accuracy: {cnn_accuracy:.4f}")
print(f"Custom CNN training time: {cnn_train_seconds:.2f} seconds")
plot_history(cnn_history, "Custom CNN")

# %% Task 4 — VGG16 transfer learning (4 marks)
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

vgg_base = VGG16(weights="imagenet", include_top=False, input_shape=(32, 32, 3))
vgg_base.trainable = False
vgg_inputs = tf.keras.layers.Input(shape=(32, 32, 3))
vgg_features = vgg_base(vgg_inputs, training=False)
vgg_features = tf.keras.layers.GlobalAveragePooling2D()(vgg_features)
vgg_features = tf.keras.layers.Dense(128, activation="relu")(vgg_features)
vgg_features = tf.keras.layers.Dropout(0.3, seed=SEED)(vgg_features)
vgg_outputs = tf.keras.layers.Dense(5, activation="softmax")(vgg_features)
vgg_model = tf.keras.Model(vgg_inputs, vgg_outputs)
vgg_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
vgg_model.summary()
x_train_vgg = preprocess_input(x_train.astype("float32"))
x_test_vgg = preprocess_input(x_test.astype("float32"))
vgg_start = time.perf_counter()
vgg_history = vgg_model.fit(x_train_vgg, y_train, epochs=3, batch_size=64, validation_split=0.2, shuffle=True, verbose=2)
vgg_train_seconds = time.perf_counter() - vgg_start
vgg_probabilities = vgg_model.predict(x_test_vgg, batch_size=128, verbose=0)
vgg_predictions = np.argmax(vgg_probabilities, axis=1)
vgg_accuracy = accuracy_score(y_test, vgg_predictions)
print(f"Frozen VGG16 test accuracy: {vgg_accuracy:.4f}")
print(f"VGG16 training time: {vgg_train_seconds:.2f} seconds")
plot_history(vgg_history, "Frozen VGG16")

# %% Task 5 — Evaluation and comparison (3 marks)
baseline_predictions = {"HOG + Linear SVM": svm_predictions, "Custom CNN": cnn_predictions, "Frozen VGG16": vgg_predictions}
baseline_times = {"HOG + Linear SVM": svm_train_seconds, "Custom CNN": cnn_train_seconds, "Frozen VGG16": vgg_train_seconds}
metric_rows = []
for model_name, predictions in baseline_predictions.items():
    metric_rows.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro precision": precision_score(y_test, predictions, average="macro", zero_division=0),
        "Macro recall": recall_score(y_test, predictions, average="macro", zero_division=0),
        "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "Training time (seconds)": baseline_times[model_name]
    })
baseline_results = pd.DataFrame(metric_rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
display(baseline_results.round(4))
best_baseline_name = baseline_results.loc[0, "Model"]
best_baseline_predictions = baseline_predictions[best_baseline_name]
print("Best baseline by test accuracy:", best_baseline_name)

metrics = ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]
ax = baseline_results.set_index("Model")[metrics].plot.bar(
    figsize=(10, 5), rot=0, ylim=(0, 1.18), width=0.8)
ax.set(title="Baseline performance on 1,000 test images",
       xlabel="Classifier", ylabel="Score (0 to 1)")
ax.legend(ncol=4, loc="upper center")
plt.tight_layout()
plt.show()

matrix_display = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_test, best_baseline_predictions, labels=np.arange(5)), display_labels=CLASS_NAMES)
matrix_display.plot(cmap="Blues", xticks_rotation=35, values_format="d")
plt.title(f"Confusion Matrix — {best_baseline_name}")
plt.tight_layout()
plt.show()

misclassified = np.flatnonzero(best_baseline_predictions != y_test)[:3]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for axis, image_index in zip(axes, misclassified):
    true_name = CLASS_NAMES[y_test[image_index]]
    predicted_name = CLASS_NAMES[best_baseline_predictions[image_index]]
    axis.imshow(x_test[image_index])
    axis.set_title(f"True: {true_name}\nPredicted: {predicted_name}")
    g = cv2.cvtColor(x_test[image_index], cv2.COLOR_RGB2GRAY)
    contrast = g.std()
    density = (cv2.Canny(g, 75, 150) > 0).mean()
    if contrast < 40:
        clue = "Low contrast may hide the outline."
    elif density > 0.23:
        clue = "Dense edges may mask the silhouette."
    else:
        clue = "Small details may be lost at 32 × 32."
    print(f"{true_name} → {predicted_name} (SD {contrast:.1f}, edges {density:.1%}) — {clue}")
    axis.set_xticks([])
    axis.set_yticks([])
plt.suptitle(f"Three Misclassified Test Images — {best_baseline_name}")
plt.tight_layout()
plt.show()
print("Misclassified examples shown:", len(misclassified))

errors = matrix_display.confusion_matrix.copy()
np.fill_diagonal(errors, 0)
a, b = np.unravel_index(errors.argmax(), errors.shape)
print(f"Most common error: {CLASS_NAMES[a]} → {CLASS_NAMES[b]} ({errors[a, b]} of 200)")

# %% Task 6 — Optimization and recommendation (3 marks)
tf.keras.utils.set_random_seed(SEED)
augmented_cnn = build_small_cnn(augmentation=True)
augmented_cnn.set_weights(initial_weights)
augmented_cnn.summary()
augmented_start = time.perf_counter()
augmented_history = augmented_cnn.fit(x_train_float, y_train, epochs=5, batch_size=64, validation_split=0.2, shuffle=True, verbose=2)
augmented_train_seconds = time.perf_counter() - augmented_start
augmented_probabilities = augmented_cnn.predict(x_test_float, batch_size=128, verbose=0)
augmented_predictions = np.argmax(augmented_probabilities, axis=1)
augmented_accuracy = accuracy_score(y_test, augmented_predictions)
augmented_precision = precision_score(y_test, augmented_predictions, average="macro", zero_division=0)
augmented_recall = recall_score(y_test, augmented_predictions, average="macro", zero_division=0)
augmented_f1 = f1_score(y_test, augmented_predictions, average="macro", zero_division=0)
print(f"Augmented CNN test accuracy: {augmented_accuracy:.4f}")
print(f"Augmented CNN training time: {augmented_train_seconds:.2f} seconds")
print(f"Macro P / R / F1 = {augmented_precision:.4f} / {augmented_recall:.4f} / {augmented_f1:.4f}")
plot_history(augmented_history, "Augmented Custom CNN")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(["CNN before\naugmentation", "CNN after\naugmentation"], [cnn_accuracy, augmented_accuracy], color=["slateblue", "seagreen"])
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("Test accuracy")
axes[0].set_xlabel("CNN variant")
axes[0].set_title("Before-and-After Test Accuracy")
axes[0].grid(axis="y", alpha=0.3)
axes[1].plot(range(1, 6), augmented_history.history["accuracy"], marker="o", label="Training")
axes[1].plot(range(1, 6), augmented_history.history["val_accuracy"], marker="o", label="Validation")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Augmented CNN Learning Curves")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

scores = baseline_results.set_index("Model")["Accuracy"].to_dict()
scores["Augmented Custom CNN"] = augmented_accuracy
cost = dict(baseline_times)
cost["Augmented Custom CNN"] = augmented_train_seconds
f1 = baseline_results.set_index("Model")["Macro F1"].to_dict()
f1["Augmented Custom CNN"] = augmented_f1
ranked = sorted(scores, key=lambda m: (scores[m], f1[m], -cost[m]), reverse=True)
winner, second = ranked[:2]
change = 100 * (augmented_accuracy - cnn_accuracy)
gap = 100 * (scores[winner] - scores[second])
print(f"I recommend {winner} for a gallery pilot based on accuracy, then macro F1 and fit time.")
print(f"It classified {scores[winner]:.1%} correctly, a gap of {gap:.1f} points over {second}.")
print(f"Its macro F1 of {f1[winner]:.3f} gives each category the same weight.")
print(f"Augmentation changed CNN accuracy by {change:+.1f} percentage points.")
print(f"The selected model took {cost[winner]:.1f} s to fit. Measure phone latency separately.")
print("Check errors on fresh gallery photos before enabling automatic sorting.")

print(pd.DataFrame({"Accuracy": scores, "Macro F1": f1, "Fit seconds": cost}).round(4))
