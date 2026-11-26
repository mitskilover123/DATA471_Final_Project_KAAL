import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

X_train = pd.read_csv("train.X", sep=r"\s+", header=None).values
X_dev   = pd.read_csv("dev.X",   sep=r"\s+", header=None).values
y_train = np.loadtxt("train.CT", dtype=int)
y_dev   = np.loadtxt("dev.CT",   dtype=int)

baselines = {
    "majority": DummyClassifier(strategy="most_frequent"),
    "logistic": LogisticRegression(max_iter=1000),
    "forest":   RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=471),
}

for name, clf in baselines.items():
    clf.fit(X_train, y_train)
    f1 = f1_score(y_dev, clf.predict(X_dev), average="macro")
    print(f"{name:10s} dev F1 = {f1:.3f}")
    
    
training_set = TrainData()
model = Model()
for epoch in range(epochs):
    training_set.shuffle() # Shuffle training set
    
for batch in training_set:
    x, y = batch
    y_pred = model(x) # get model predictions
    error = criterion(y_pred, y) # Calculate average loss
    error.backwards() # Do backprop
    model.update() # Update Model Weights
    # Eval on Dev Set
    # Early Stop