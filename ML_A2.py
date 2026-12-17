import numpy as np

IMG_SIZE = 28


def load_raw_mnist():
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        images = data.data.reshape(-1, IMG_SIZE, IMG_SIZE).astype(np.uint8)
        labels = data.target.astype(int)
        return images, labels
    except ValueError as error:
        if "md5 checksum" not in str(error).lower():
            raise
        print("OpenML returned a file with an invalid checksum; using the local MNIST files.")

    import gzip
    import struct
    from pathlib import Path
    from urllib.request import urlretrieve

    data_dir = Path(__file__).resolve().parent / "data" / "mnist"
    data_dir.mkdir(parents=True, exist_ok=True)
    filenames = (
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    )
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    for filename in filenames:
        path = data_dir / filename
        if not path.exists():
            print(f"Downloading {filename}...")
            urlretrieve(base_url + filename, path)

    def read_images(path):
        with gzip.open(path, "rb") as stream:
            magic, count, rows, columns = struct.unpack(">IIII", stream.read(16))
            if magic != 2051 or (rows, columns) != (IMG_SIZE, IMG_SIZE):
                raise ValueError(f"Invalid MNIST image file: {path.name}")
            pixels = np.frombuffer(stream.read(), dtype=np.uint8)
            if pixels.size != count * rows * columns:
                raise ValueError(f"Incomplete MNIST image file: {path.name}")
            return pixels.reshape(count, rows, columns)


    def read_labels(path):
        with gzip.open(path, "rb") as stream:
            magic, count = struct.unpack(">II", stream.read(8))
            if magic != 2049:
                raise ValueError(f"Invalid MNIST label file: {path.name}")
            labels = np.frombuffer(stream.read(), dtype=np.uint8)
            if labels.size != count:
                raise ValueError(f"Incomplete MNIST label file: {path.name}")
            return labels

    images = np.concatenate((read_images(data_dir / filenames[0]),
                             read_images(data_dir / filenames[2])))
    labels = np.concatenate((read_labels(data_dir / filenames[1]),
                             read_labels(data_dir / filenames[3])))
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
        pass

    def update_parameters(self, learning_rate):
        pass


if __name__ == "__main__":
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_data()

    print("Input size:", X_train.shape[1])

    nn = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_layers=[128, 64],
        output_size=1,
        hidden_activation="relu"
    )

    predictions = nn.forward(X_train)

    print("Predictions shape:", predictions.shape)
