import pandas as pd
import numpy as np
import argparse
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

def feature_engineer():
    ...

def predict(dev_x, model, path):
    
    dev_x = pd.read_csv(path, sep=r"\s+", header=None).values
    
    model = pickle.load(model)
    
    predictions = model.predict(feature_engineer(dev_x))
    np.save(path, predictions, fmt="%d")
    
    
def train(trainx, trainy, devx, devy, model_file):
    
    X_train = pd.read_csv(trainx, sep=r"\s+", header=None).values
    X_dev   = pd.read_csv(devx,   sep=r"\s+", header=None).values
    y_train = np.loadtxt(trainy, dtype=int)
    y_dev   = np.loadtxt(devy,   dtype=int)
        
    #best baseline dev
    model = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=1, random_state=471)
    
    model.fit(X_train, y_train)
    
    predict = model.predict(X_dev)
    print("dev macro-F1: ", round(f1_score(y_dev, predict, average="macro")))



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
    
    parser.add_argument('--model', default='model.npz', help='Path to model file to be written (train) or read (predict), default "model.npz".')
    parser.add_argument('--preds', help='Path to write predictions npy file (predict).')
    
    #allows access to the value or file given a specific argument
    args = parser.parse_args()

    if args.predict:
        predict(args.devx, args.model, args.preds)
        
    if args.train:
        train(args.trainx, args.trainy, args.devx, args.devy, args.model)
        
main()