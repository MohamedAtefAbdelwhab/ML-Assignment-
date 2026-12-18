import numpy as np

IMG_SIZE = 28
MNIST_CLASS_NAMES = ("0", "1")


def load_raw_mnist():
    from pathlib import Path

    base_dir = Path(__file__).resolve().parent
    candidates = (
        base_dir / "archive",
        base_dir / "data" / "mnist",
        base_dir,
    )
    data_dir = next(
        (path for path in candidates
         if (path / "train-images.idx3-ubyte").exists()),
        None,
    )
    if data_dir is None:
        raise FileNotFoundError(
            "MNIST IDX files were not found. Place them in "
            "the archive folder or data/mnist folder."
        )

    train_images = np.fromfile(data_dir / "train-images.idx3-ubyte", dtype=np.uint8)[16:]
    train_labels = np.fromfile(data_dir / "train-labels.idx1-ubyte", dtype=np.uint8)[8:]
    test_images = np.fromfile(data_dir / "t10k-images.idx3-ubyte", dtype=np.uint8)[16:]
    test_labels = np.fromfile(data_dir / "t10k-labels.idx1-ubyte", dtype=np.uint8)[8:]

    images = np.concatenate((
        train_images.reshape(-1, IMG_SIZE, IMG_SIZE),
        test_images.reshape(-1, IMG_SIZE, IMG_SIZE),
    ))
    labels = np.concatenate((train_labels, test_labels))
    return images, labels

def filter_two_classes(images, labels, class_a=0, class_b=1):
    # keep only the two digits, relabel as 0/1
    mask = (labels == class_a) | (labels == class_b)
    images = images[mask]
    labels = (labels[mask] == class_b).astype(np.float64)
    return images, labels


def clean_data(images, labels):
    images = np.asarray(images, dtype=np.float64)
    # drop nan, blank images and bad labels
    flat = images.reshape(len(images), -1)
    keep = ~np.isnan(flat).any(axis=1)
    keep &= flat.max(axis=1) > 0
    keep &= np.isin(labels, [0.0, 1.0])
    print(f"removed {int((~keep).sum())} bad samples, kept {int(keep.sum())}")
    return images[keep], labels[keep]


def preprocess(images):
    # pixels 0-255 -> 0-1
    images = images / 255.0
    return images.reshape(len(images), -1)


def split_data(X, y, train=0.70, val=0.15, test=0.15, seed=42):
    # split each class separately so ratios stay equal
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []

    for c in (0.0, 1.0):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_tr = int(len(idx) * train)
        n_va = int(len(idx) * val)
        tr_idx.append(idx[:n_tr])
        va_idx.append(idx[n_tr:n_tr + n_va])
        te_idx.append(idx[n_tr + n_va:])

    tr_idx, va_idx, te_idx = (rng.permutation(np.concatenate(i)) for i in (tr_idx, va_idx, te_idx))
    # y as column (N, 1)
    y = y.reshape(-1, 1)
    return (X[tr_idx], y[tr_idx]), (X[va_idx], y[va_idx]), (X[te_idx], y[te_idx])


def load_data(class_a=0, class_b=1, seed=42, verbose=True):
    images, labels = load_raw_mnist()
    images, labels = filter_two_classes(images, labels, class_a, class_b)
    images, labels = clean_data(images, labels)
    X = preprocess(images)
    train, val, test = split_data(X, labels, seed=seed)

    if verbose:
        for name, (Xs, ys) in zip(("train", "val", "test"), (train, val, test)):
            print(f"{name}: X={Xs.shape} y={ys.shape} "
                  f"class0={int((ys == 0).sum())} class1={int((ys == 1).sum())}")
    return train, val, test


import numpy as np


class NeuralNetwork:

    def __init__(
            self,
            input_size,
            hidden_layers,
            output_size,
            hidden_activation="relu"
    ):

        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size

        if input_size <= 0 or output_size != 1:
            raise ValueError("Input and output sizes must be valid")

        if not hidden_layers or any(n <= 0 for n in hidden_layers):
            raise ValueError("Hidden layers must contain positive neuron counts")

        hidden_activation = hidden_activation.lower()

        if hidden_activation not in ["relu", "sigmoid"]:
            raise ValueError("Activation must be relu or sigmoid")

        self.hidden_activation = hidden_activation

        self.activation_functions = {
            "relu": self.relu,
            "sigmoid": self.sigmoid
        }

        self.activation = self.activation_functions[
            self.hidden_activation
        ]

        self.weights = []
        self.biases = []

        self.activations = []
        self.z_values = []

        self.initialize_parameters()

    def relu(self, Z):
        return np.maximum(0, Z)

    def sigmoid(self, Z):
        Z = np.clip(Z, -500, 500)
        return 1 / (1 + np.exp(-Z))

    def softmax(self, Z):
        Z =Z -np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z)
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def initialize_parameters(self):

        layer_sizes = (
                [self.input_size] +
                self.hidden_layers +
                [self.output_size]
        )

        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):

            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]

            if i < len(layer_sizes) - 2:

                if self.hidden_activation == "relu":

                    W = np.random.randn(fan_in, fan_out) * np.sqrt(2 / fan_in)

                else:

                    W = np.random.randn(fan_in, fan_out ) * np.sqrt(2 / (fan_in + fan_out))

            else:

                W = np.random.randn(
                    fan_in, fan_out
                ) * np.sqrt(2 / fan_in)

            b = np.zeros((1, fan_out))

            self.weights.append(W)
            self.biases.append(b)

    def forward(self, X):

        X = np.asarray(X, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.shape[1] != self.input_size:
            raise ValueError("Input shape does not match input_size")

        A = X

        self.activations = [A]
        self.z_values = []

        for i in range(len(self.weights)):

            Z = A @ self.weights[i] + self.biases[i]

            self.z_values.append(Z)

            if i == len(self.weights) - 1:
                A = self.sigmoid(Z)

            else:
                A = self.activation(Z)

            self.activations.append(A)

        return A

    def backward(self, y_true):
        y_true = np.asarray(y_true, dtype=np.float64)

        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)

        m = y_true.shape[0]

        if not self.activations or not self.z_values:
            raise ValueError("Run forward() before backward()")

        if self.activations[-1].shape != y_true.shape:
            raise ValueError("y_true shape does not match predictions")

        self.dweights = [None] * len(self.weights)
        self.dbiases = [None] * len(self.biases)

        dZ = self.activations[-1] - y_true

        for i in reversed(range(len(self.weights))):
            A_prev = self.activations[i]

            self.dweights[i] = (A_prev.T @ dZ) / m
            self.dbiases[i] = np.mean(dZ, axis=0, keepdims=True)

            if i > 0:
                dA = dZ @ self.weights[i].T

                if self.hidden_activation == "relu":
                    dZ = dA * (self.z_values[i - 1] > 0)
                else:
                    A_hidden = self.activations[i]
                    dZ = dA * A_hidden * (1 - A_hidden)

    def update_parameters(self, learning_rate):
        if not hasattr(self, "dweights") or not hasattr(self, "dbiases"):
            raise ValueError("Run backward() before update_parameters()")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * self.dweights[i]
            self.biases[i] -= learning_rate * self.dbiases[i]

    def binary_cross_entropy(self, y_true, probabilities=None):
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
        if probabilities is None:
            raise ValueError("probabilities must be provided for loss calculation")

        probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1, 1)
        probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
        loss = -np.mean(
            y_true * np.log(probabilities)
            + (1 - y_true) * np.log(1 - probabilities)
        )
        return float(loss)

    def train(
            self,
            X_train,
            y_train,
            X_val=None,
            y_val=None,
            epochs=20,
            learning_rate=0.05,
            batch_size=64,
            seed=42,
            print_every=1
    ):
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)

        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("X_train and y_train must contain the same number of samples")
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        rng = np.random.default_rng(seed)
        history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

        for epoch in range(1, epochs + 1):
            indices = rng.permutation(len(X_train))

            for start in range(0, len(X_train), batch_size):
                batch_idx = indices[start:start + batch_size]
                X_batch = X_train[batch_idx]
                y_batch = y_train[batch_idx]

                probabilities = self.forward(X_batch)
                self.backward(y_batch)
                self.update_parameters(learning_rate)

            train_probabilities = self.forward(X_train)
            train_loss = self.binary_cross_entropy(y_train, train_probabilities)
            train_accuracy = np.mean(
                (train_probabilities >= 0.5).astype(np.float64) == y_train
            )
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(float(train_accuracy))

            if X_val is not None and y_val is not None:
                val_probabilities = self.forward(X_val)
                y_val = np.asarray(y_val, dtype=np.float64).reshape(-1, 1)
                val_loss = self.binary_cross_entropy(y_val, val_probabilities)
                val_accuracy = np.mean(
                    (val_probabilities >= 0.5).astype(np.float64) == y_val
                )
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(float(val_accuracy))
            else:
                val_loss = None
                val_accuracy = None

            if print_every > 0 and epoch % print_every == 0:
                message = (
                    f"Epoch {epoch}/{epochs} - "
                    f"train_loss: {train_loss:.4f} - "
                    f"train_acc: {train_accuracy:.4f}"
                )
                if val_loss is not None:
                    message += (
                        f" - val_loss: {val_loss:.4f} "
                        f"- val_acc: {val_accuracy:.4f}"
                    )
                print(message)

        return history

    def predict(self, test_sample):
        sample = np.asarray(test_sample, dtype=np.float64)
        if sample.ndim == 1:
            sample = sample.reshape(1, -1)

        probability = self.forward(sample)[0, 0]
        predicted_class = int(probability >= 0.5)
        print(
            f"Predicted class: {MNIST_CLASS_NAMES[predicted_class]} "
            f"(probability={probability:.4f})"
        )
        return predicted_class

    def evaluate(self, X_test, y_test):
        X_test = np.asarray(X_test, dtype=np.float64)
        y_test = np.asarray(y_test, dtype=np.float64).reshape(-1)

        probabilities = self.forward(X_test).reshape(-1)
        predictions = (probabilities >= 0.5).astype(np.int64)
        y_true = y_test.astype(np.int64)

        accuracy = float(np.mean(predictions == y_true))
        loss = self.binary_cross_entropy(y_true, probabilities)

        true_negative = int(np.sum((y_true == 0) & (predictions == 0)))
        false_positive = int(np.sum((y_true == 0) & (predictions == 1)))
        false_negative = int(np.sum((y_true == 1) & (predictions == 0)))
        true_positive = int(np.sum((y_true == 1) & (predictions == 1)))

        print(f"Test loss: {loss:.4f}")
        print(f"Test accuracy: {accuracy:.4f}")
        print("Confusion matrix [[TN, FP], [FN, TP]]:")
        print(np.array([[true_negative, false_positive],
                        [false_negative, true_positive]]))

        return {
            "loss": loss,
            "accuracy": accuracy,
            "confusion_matrix": np.array(
                [[true_negative, false_positive],
                 [false_negative, true_positive]]
            )
        }


def positive_integer_list(prompt):
    while True:
        try:
            raw = input(prompt).strip()
            values = [int(value) for value in raw.split(",")]
            if not values or any(value <= 0 for value in values):
                raise ValueError
            return values
        except ValueError:
            print("Enter one or more positive integers separated by commas.")


def positive_float(prompt, default):
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = float(raw)
            if value <= 0:
                raise ValueError
            return value
        except ValueError:
            print("Please enter a positive number.")


def positive_int(prompt, default):
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = int(raw)
            if value <= 0:
                raise ValueError
            return value
        except ValueError:
            print("Please enter a positive integer.")


if __name__ == "__main__":
    np.random.seed(42)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_data()

    print("Input size:", X_train.shape[1])
    hidden_layers = positive_integer_list(
        "Enter hidden neurons by layer (example: 128,64): "
    )

    while True:
        hidden_activation = input(
            "Choose hidden activation (relu/sigmoid): "
        ).strip().lower()
        if hidden_activation in ("relu", "sigmoid"):
            break
        print("Invalid choice. Enter relu or sigmoid.")

    epochs = positive_int("Enter number of epochs [20]: ", 20)
    learning_rate = positive_float("Enter learning rate [0.05]: ", 0.05)
    batch_size = positive_int("Enter batch size [64]: ", 64)

    nn = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_layers=hidden_layers,
        output_size=1,
        hidden_activation=hidden_activation
    )

    nn.train(
        X_train,
        y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        seed=42
    )

    nn.evaluate(X_test, y_test)
    nn.predict(X_test[0])
