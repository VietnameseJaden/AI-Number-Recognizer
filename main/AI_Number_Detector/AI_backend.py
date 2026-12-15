from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.utils import to_categorical

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mnist_digit_model.keras"
PLOT_DIR = BASE_DIR / "plots"

PLOT_DIR.mkdir(exist_ok=True)

EPOCHS = 4
BATCH_SIZE = 128
NUM_CLASSES = 10

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("\n========== MNIST DATASET ==========")
print(f"Training Images:   {len(X_train):,}")
print(f"Testing Images:    {len(X_test):,}")
print(f"Image Dimensions:  {X_train.shape[1:]}")
print(f"Number of Classes: {NUM_CLASSES}")
print("===================================")

plt.figure(figsize=(8, 8))

for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_train[i], cmap="gray")
    plt.title(f"Digit: {y_train[i]}")
    plt.axis("off")

plt.suptitle("MNIST Dataset Samples")
plt.tight_layout()
plt.savefig(PLOT_DIR / "MNIST_samples.png", dpi=300)
plt.close()

# Preserve spatial dimensions for CNN
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# Normalize pixel values between 0 and 1
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# One-hot encode classification labels
Y_train = to_categorical(y_train, NUM_CLASSES)
Y_test = to_categorical(y_test, NUM_CLASSES)

model = Sequential([

    Input(shape=(28, 28, 1)),

    # First convolutional layer
    Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),

    MaxPooling2D(pool_size=(2, 2)),

    # Second convolutional layer
    Conv2D(
        filters=64,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),

    MaxPooling2D(pool_size=(2, 2)),

    # Convert feature maps into a vector
    Flatten(),

    # Fully connected hidden layer
    Dense(128, activation="relu"),

    # Prevent overfitting
    Dropout(0.2),

    # Output classification layer
    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

print("\n========== CNN ARCHITECTURE ==========\n")

model.summary()

print(f"\nTotal Parameters: {model.count_params():,}")

print("\n========== TRAINING CONFIGURATION ==========")
print(f"Epochs:           {EPOCHS}")
print(f"Batch Size:       {BATCH_SIZE}")
print("Validation Split: 10%")
print("Optimizer:        Adam")
print("Loss Function:    Categorical Cross-Entropy")
print("============================================\n")

history = model.fit(
    X_train,
    Y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1,
    verbose=1
)

print("\n========== MODEL EVALUATION ==========\n")

test_loss, test_accuracy = model.evaluate(
    X_test,
    Y_test,
    verbose=1
)

model.save(MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")

print("\n========== MODEL PERFORMANCE ==========")

print(
    f"Training Accuracy:   "
    f"{history.history['accuracy'][-1]:.2%}"
)

print(
    f"Validation Accuracy: "
    f"{history.history['val_accuracy'][-1]:.2%}"
)

print(f"Testing Accuracy:    {test_accuracy:.2%}")

print(
    f"Training Loss:       "
    f"{history.history['loss'][-1]:.4f}"
)

print(
    f"Validation Loss:     "
    f"{history.history['val_loss'][-1]:.4f}"
)

print(f"Testing Loss:        {test_loss:.4f}")
print(f"Total Parameters:    {model.count_params():,}")

print("=======================================\n")

epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    history.history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(list(epochs))
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "epoch_vs_accuracy.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history.history["loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    history.history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Categorical Cross-Entropy Loss")
plt.xticks(list(epochs))
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "epoch_vs_loss.png",
    dpi=300
)

plt.close()



print("\n========== GENERATING PREDICTIONS ==========\n")

predictions = model.predict(X_test, verbose=1)

predicted_labels = np.argmax(predictions, axis=1)

correct_indices = np.where(
    predicted_labels == y_test
)[0]

incorrect_indices = np.where(
    predicted_labels != y_test
)[0]

accuracy = len(correct_indices) / len(X_test)

print("\n========== CLASSIFICATION RESULTS ==========")
print(f"Total Predictions:     {len(X_test):,}")
print(f"Correct Predictions:   {len(correct_indices):,}")
print(f"Incorrect Predictions: {len(incorrect_indices):,}")
print(f"Classification Accuracy: {accuracy:.2%}")
print("============================================")




plt.figure(figsize=(9, 9))

for i, index in enumerate(correct_indices[:9]):

    plt.subplot(3, 3, i + 1)

    plt.imshow(
        X_test[index].reshape(28, 28),
        cmap="gray"
    )

    confidence = predictions[
        index, predicted_labels[index]
    ]

    plt.title(
        f"Predicted: {predicted_labels[index]}\n"
        f"Actual: {y_test[index]}\n"
        f"Confidence: {confidence:.1%}"
    )

    plt.axis("off")

plt.suptitle("Correct CNN Predictions")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "correct_plot.png",
    dpi=300
)

plt.close()



plt.figure(figsize=(9, 9))

for i, index in enumerate(incorrect_indices[:9]):

    plt.subplot(3, 3, i + 1)

    plt.imshow(
        X_test[index].reshape(28, 28),
        cmap="gray"
    )

    confidence = predictions[
        index, predicted_labels[index]
    ]

    plt.title(
        f"Predicted: {predicted_labels[index]}\n"
        f"Actual: {y_test[index]}\n"
        f"Confidence: {confidence:.1%}"
    )

    plt.axis("off")

plt.suptitle("Incorrect CNN Predictions")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "incorrect_plot.png",
    dpi=300
)

plt.close()



print("\n========== TRAINING COMPLETE ==========")
print(f"Model Location: {MODEL_PATH}")
print(f"Plots Location: {PLOT_DIR}")
print("=======================================")
