import pickle
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# LOAD DATASET

iris = load_iris()

X = iris.data

y = iris.target

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# BASE ESTIMATOR

base_model = DecisionTreeClassifier(max_depth=1)

# MODEL TRAINING

model = AdaBoostClassifier(
    estimator=base_model, n_estimators=100, learning_rate=0.5, random_state=42
)

model.fit(X_train, y_train)

# PREDICTIONS

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# SAVE MODEL

with open("models/adaboost_classifier.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully.")
