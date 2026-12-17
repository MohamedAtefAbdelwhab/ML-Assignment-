# MNIST Binary Classification

This project classifies MNIST digits 0 and 1 with a neural network implemented in NumPy.

## Dataset setup

The MNIST archive is included as `archive.zip`. Extract it once into `data/mnist` before running the program. On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force data\mnist
Expand-Archive -LiteralPath archive.zip -DestinationPath data\mnist
```

The program reads the four IDX files directly from `data/mnist`; it does not download or extract data itself.

## Run

Install NumPy, then run `ML_A2.py` from PyCharm or a terminal:

```powershell
python -m pip install -r requirements.txt
python ML_A2.py
```
