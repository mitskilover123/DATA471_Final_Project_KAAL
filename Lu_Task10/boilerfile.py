# Lu Franco
# DATE
# DATA471 Final Project / Task10

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier

### TBA: move to jyputer notebook?

DATA = "task10_data"

# load split loads given split data from task folder
def load_split(split):
    X = np.loadtxt(f"{DATA}/{split}.X", dtype=np.float64)
    y = np.loadtxt(f"{DATA}/{split}.CT", dtype=np.int64)
    return X, y

X_train, y_train = load_split("train")
X_dev, y_dev = load_split('dev')
class_names = [line.split()[1] for line in open(f"{DATA}/classes.txt") if line.strip()]


## sanity check new
## sanity checks now need to be compared to the README
## so just a quick overview of shapes and classes should 
## be enough

print("train", X_train.shape, y_train.shape)
print("dev  ", X_dev.shape, y_dev.shape)
print("class counts train:", np.bincount(y_train))
print("class counts dev:  ", np.bincount(y_dev))