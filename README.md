# First Machine Learning Classifier

A small supervised-learning project that trains a **Decision Tree classifier**
with Scikit-Learn and evaluates its predictions on held-out data.

## Dataset

This project uses Scikit-Learn's built-in Iris dataset. It contains measurements
of 150 flowers and predicts one of three species. The built-in dataset keeps
the project self-contained, with no separate data download. It demonstrates
the same train/test and evaluation workflow used in a house-price project, but
house prices are a regression task while Iris species prediction is
classification.

## Project files

- `main.py` — loads the data, splits it into training and test sets, trains the
  model, and prints evaluation metrics.
- `requirements.txt` — lists the Python package needed to run the project.

## Setup and run

Use Python 3.9 or newer. From this folder, run:

```bash
python -m pip install -r requirements.txt
python main.py
```

## What the code does

1. Loads the Iris features and their known species labels.
2. Splits the data into 80% training data and 20% test data. A fixed random
   seed makes the split repeatable, and stratification keeps class proportions
   balanced.
3. Fits a Decision Tree using only the training data.
4. Predicts species for the held-out test data.
5. Prints accuracy, a confusion matrix, and mean squared error (MSE).

## Understanding the metrics

- **Accuracy** is the share of test examples classified correctly.
- **Confusion matrix** shows counts of actual and predicted classes. Rows are
  actual classes and columns are predicted classes, in the printed class order.
- **MSE** is the average squared difference between the numeric class IDs and
  predictions. It is mainly used for regression; here it is included because
  the project asks for it, but accuracy and the confusion matrix are more
  meaningful for classification.
