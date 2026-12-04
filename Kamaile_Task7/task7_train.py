import pandas as pd
import numpy as np
import argparse
import gzip, pickle
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

#predict and save as .CT
def predict(x, model, path):
    
    x = pd.read_csv(x, sep=r"\s+", header=None).values
    
    #compressed file open
    with gzip.open("final_model.pkl.gz", "rb") as f:
        model = pickle.load(f)
    
    predictions = model.predict(x)
    np.savetxt(path, predictions, fmt="%d")
    
        
def train(trainx, trainy, devx, devy):
    X_train = pd.read_csv(trainx, sep=r"\s+", header=None).values
    X_dev   = pd.read_csv(devx,   sep=r"\s+", header=None).values
    y_train = np.loadtxt(trainy, dtype=int)
    y_dev   = np.loadtxt(devy,   dtype=int)
    
    #best model! 0.9478
    model = make_pipeline(StandardScaler(), HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, max_leaf_nodes=200, l2_regularization=0.5, random_state=471))
    
    model.fit(X_train, y_train)
    
    predict = model.predict(X_dev)
    print("dev macro-F1: ", round(f1_score(y_dev, predict, average="macro"), 4))
    
    with gzip.open("final_model.pkl.gz", "wb", compresslevel=9) as f:
        pickle.dump(model, f)
        

def main():
    # create command line arguments
    parser = argparse.ArgumentParser(prog='task7_train.py')

    # (--train | --predict)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train', action='store_true', help='Train a mmultinomial logistic regression model from X and Y..')
    group.add_argument('--predict', action='store_true', help='Run prediction on a dev/test set using a trained model.')

    #other parameters
    parser.add_argument('--trainx', help='Path to training inputs npy file.')
    parser.add_argument('--trainy', help='Path to training targets npy file (class labels).')
    
    parser.add_argument('--devx', help='Path to dev inputs npy file.')
    parser.add_argument('--devy', help='Path to dev targets npy file (class labels).')
    
    parser.add_argument('--model', default='final_model.pkl.gz', help='Path to model file to be written (train) or read (predict), default "model.npz".')
    parser.add_argument('--path', default='task7_preds.CT', help='Path to write predictions npy file (predict).')
    
    #allows access to the value or file given a specific argument
    args = parser.parse_args()

    if args.predict:
        predict(args.devx, args.model, args.path)
        
    if args.train:
        train(args.trainx, args.trainy, args.devx, args.devy)
        
main()