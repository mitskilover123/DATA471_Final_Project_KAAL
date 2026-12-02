import pandas as pd
import numpy as np
import argparse
import pickle
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

def feature_engineer(x):
    #try interaction terms
    soil_x_wilderness = (x[:, 10:14].argmax(axis=1)) * (x[:, 14:54].argmax(axis=1))
    
    #add new interaction feature column to og data
    return np.column_stack([x, soil_x_wilderness])


#predict and save as .CT
def predict(x, model, path):
    
    x = feature_engineer(pd.read_csv(x, sep=r"\s+", header=None).values)
    
    with open(model, "rb") as f:
        model = pickle.load(f)
    
    predictions = model.predict(x)
    np.save(path, predictions, fmt="%d")
    
    
#too large to save file...
# # best baseline score - randomforestclassification
# def train_forest(trainx, trainy, devx, devy, model_file):
    
#     X_train = feature_engineer(pd.read_csv(trainx, sep=r"\s+", header=None).values)
#     X_dev   = feature_engineer(pd.read_csv(devx,   sep=r"\s+", header=None).values)
#     y_train = np.loadtxt(trainy, dtype=int)
#     y_dev   = np.loadtxt(devy,   dtype=int)

#     #best model! dev score = 0.9434 (0.0064 above reference dev)
#     final_model = RandomForestClassifier(n_estimators=300, max_features=None, max_depth=30, min_samples_leaf=1, criterion='log_loss')
    
#     final_model.fit(X_train, y_train)
    
#     predict = final_model.predict(X_dev)
#     print("dev macro-F1: ", round(f1_score(y_dev, predict, average="macro"), 4))
    
#     with open(model_file, "wb") as f:
#         pickle.dump(final_model, f)
        
        
def train(trainx, trainy, devx, devy, model_file):
    X_train = feature_engineer(pd.read_csv(trainx, sep=r"\s+", header=None).values)
    X_dev   = feature_engineer(pd.read_csv(devx,   sep=r"\s+", header=None).values)
    y_train = np.loadtxt(trainy, dtype=int)
    y_dev   = np.loadtxt(devy,   dtype=int)

    #best model! dev score = 0.9434 (0.0064 above reference dev)
    model = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, max_leaf_nodes=200, min_samples_leaf=10, l2_regularization=0.5, early_stopping=True)
    
    # param_grid = {
    # 'max_iter': [500, 1000, 1500, 2000],
    # 'max_leaf_nodes': [100, 200, 300],
    # 'min_samples_leaf': [5, 10, 15, 20],
    # 'l2_regularization': [0, 0.01, 0.05, 0.1]
    # }       
    
    # random_search = RandomizedSearchCV(model, param_grid, cv=2, scoring='f1_macro', n_jobs=1)
    
    model.fit(X_train, y_train)
    
    # print("Best parameters found: ", random_search.best_params_)
    
    predict = model.predict(X_dev)
    print("dev macro-F1: ", round(f1_score(y_dev, predict, average="macro"), 4))
    
    with open(model_file, "wb") as f:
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
    
    parser.add_argument('--model', default='model.npz', help='Path to model file to be written (train) or read (predict), default "model.npz".')
    parser.add_argument('--path', default='task7_preds.CT', help='Path to write predictions npy file (predict).')
    
    #allows access to the value or file given a specific argument
    args = parser.parse_args()

    if args.predict:
        predict(args.devx, args.model, args.path)
        
    if args.train:
        train(args.trainx, args.trainy, args.devx, args.devy, args.model)
        
main()