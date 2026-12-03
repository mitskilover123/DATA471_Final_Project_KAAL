import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

X_train = pd.read_csv("/Users/kamailecorrea/Desktop/DATA471/final project/task01_dry_bean/train.X", sep=r"\s+", header=None).values
X_dev   = pd.read_csv("/Users/kamailecorrea/Desktop/DATA471/final project/task01_dry_bean/dev.X",   sep=r"\s+", header=None).values
y_train = np.loadtxt("/Users/kamailecorrea/Desktop/DATA471/final project/task01_dry_bean/train.CT", dtype=int)
y_dev   = np.loadtxt("/Users/kamailecorrea/Desktop/DATA471/final project/task01_dry_bean/dev.CT",   dtype=int)

baselines = {
    "majority": DummyClassifier(),
    "logistic": LogisticRegression(),
    "forest":   RandomForestClassifier(),
    "hist-gradient-boost": HistGradientBoostingClassifier(),
    "mlp classifier": MLPClassifier(),
    "sgdclass": SGDClassifier(), 
    "linearSVC": LinearSVC()
    
}

for name, clf in baselines.items():
    clf.fit(X_train, y_train)
    f1 = f1_score(y_dev, clf.predict(X_dev), average="macro")
    print(f"{name:10s} dev F1 = {f1:.3f}")