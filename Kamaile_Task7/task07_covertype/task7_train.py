import pandas as pd
import numpy as np
import argparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score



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
    
    parser.add_argument('--model', default='model.npz', help='Path to model file to be written (train) or read (predict/eval), default "model.npz".')
    parser.add_argument('--preds', help='Path to write predictions npy file (predict).')
    
    
    #allows access to the value or file given a specific argument
    args = parser.parse_args()

    if args.predict:
        predict(args.devx, args.model, args.preds)
        
    if args.train:
        task = "classification"
        train(task, args.trainx, args.trainy, args.devx, args.devy, args.model, args.lr, args.max_steps, args.mb, args.patience, args.dev_freq, args.verbose, args.L, args.activation, args.C)
        
main()