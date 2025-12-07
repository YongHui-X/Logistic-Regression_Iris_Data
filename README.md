# Logistic Regression on Iris Dataset

This repository demonstrates the implementation of a **Logistic Regression** model for multi-class classification using the Iris dataset. The goal is to predict the species of iris flowers based on their features.

## Dataset

- The dataset used is `iris-data-clean.csv`.
- Features include:
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width
- Target column: `Class`, which has been converted to numeric labels:
  - Setosa = 0
  - Virginica = 1
  - Versicolor = 2

## Steps

1. **Load the dataset** using pandas.
2. **Preprocess the target column** to map species names to numeric values.
3. **Split the dataset** into training and testing sets.
4. **Train a Logistic Regression model** using scikit-learn.
5. **Predict and evaluate** the model using accuracy score.

## Code Example

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv('iris-data-clean.csv')

# Features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Predict and calculate accuracy
y_pred = model.predict(X_test)

```
# Results

The model achieves an accuracy of approximately 0.86 on the test set (may vary depending on the split and preprocessing).
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

