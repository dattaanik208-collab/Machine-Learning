"""Train and evaluate a simple house-price classification model.

This beginner project uses Scikit-Learn's built-in Iris dataset so it can run
without downloading a separate dataset. The Decision Tree predicts the flower
species from four measurements; the supervised learning workflow is the same
as for other classification tasks.
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main():
    # Load a small, ready-to-use labeled classification dataset.
    iris = load_iris()
    features = iris.data
    labels = iris.target

    # Keep the class proportions similar in both sets and make results repeatable.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # Create and train the Decision Tree classifier.
    model = DecisionTreeClassifier(random_state=42, max_depth=3)
    model.fit(X_train, y_train)

    # Predict labels for examples the model did not train on.
    predictions = model.predict(X_test)

    # Calculate the requested evaluation metrics.
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)

    print("First Machine Learning Classifier")
    print("==================================")
    print(f"Dataset: Iris ({len(features)} samples, {len(iris.target_names)} classes)")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"\nAccuracy: {accuracy:.2%}")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(matrix)
    print(f"\nMean squared error (MSE): {mse:.4f}")
    print("\nClass order:")
    for class_id, class_name in enumerate(iris.target_names):
        print(f"  {class_id}: {class_name}")


if __name__ == "__main__":
    main()
