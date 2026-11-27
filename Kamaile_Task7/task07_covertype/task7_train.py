import pandas as pd
import numpy as np
import argparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

def predict(dev_x, model, path):
    
    model = np.load(model)
    
    
def train(trainx, trainy, devx, devy, model_file, ):
    
    X_train = pd.read_csv("train.X", sep=r"\s+", header=None).values
    X_dev   = pd.read_csv("dev.X",   sep=r"\s+", header=None).values
    y_train = np.loadtxt("train.CT", dtype=int)
    y_dev   = np.loadtxt("dev.CT",   dtype=int)
        
    #best baseline dev
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10,
        min_samples_leaf=1, random_state=471)
    
    model.fit(X_train, y_train)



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
    parser.add_argument('--lr', type=float, help='Learning rate for gradient descent')
    parser.add_argument('--max-steps', default=5000, type=int, help='Max MB-SGD, default 5000.') 
    parser.add_argument('--mb', default=32, type=int, help='Minibatch size, default 32.')
    parser.add_argument('--patience', default=10, type=int, help='Early stopping patience in number of dev evals without improvement, default 10.')
    parser.add_argument('--dev_freq', type=int, default=500, help='Evaluate on the dev set every this number of gradient steps, default 500.')
    
    
    #allows access to the value or file given a specific argument
    args = parser.parse_args()

    if args.predict:
        predict(args.devx, args.model, args.preds)
        
    if args.train:
        
        train(args.trainx, args.trainy, args.devx, args.devy, args.model, args.lr, args.max_steps, args.mb, args.patience, args.dev_freq, args.verbose, args.L, args.activation, args.C)
        
main()