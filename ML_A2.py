import numpy as np

IMG_SIZE = 28


def load_raw_mnist():
    from sklearn.datasets import fetch_openml
    data = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    images = data.data.reshape(-1, IMG_SIZE, IMG_SIZE).astype(np.uint8)
    labels = data.target.astype(int)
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


if __name__ == "__main__":
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_data()
    print("Input size:", X_train.shape[1])