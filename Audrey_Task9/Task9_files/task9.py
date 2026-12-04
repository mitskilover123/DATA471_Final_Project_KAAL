import argparse
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils import shuffle
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
import pickle


def train_mode(trainx, trainy, devx, devy, model, vectorizer):
    with open(trainx, "r") as file:
        X_train = file.readlines()

    with open(trainy, "r") as file:
        y_train = file.readlines()
        y_train = [int(label.strip()) for label in y_train]

    X_train, y_train = shuffle(X_train, y_train, random_state=42)

    with open(devx, "r") as file:
        X_dev = file.readlines()
    with open(devy, "r") as file:
        y_dev = file.readlines()
        y_dev = [int(label.strip()) for label in y_dev]

    X_dev, y_dev = shuffle(X_dev, y_dev, random_state=42)

    #vectorizing
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 9), min_df=4, max_df=0.9, sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    with open(vectorizer, "wb") as file:
        pickle.dump(vectorizer, file)

    #fitting
    best_model = LinearSVC(max_iter=10000, C=10)
    best_model.fit(X_train_tfidf, y_train)

    with open(model, "wb") as file:
        pickle.dump(best_model, file)

    # dev score
    X_dev_tfidf = vectorizer.transform(X_dev)
    dev_pred = best_model.predict(X_dev_tfidf)
    print("F1 Score for dev: ", f1_score(y_dev, dev_pred, average='macro'))
    

def predict_mode(model, vectorizer, testx, testy):
    with open(testx, "r") as file:
        X_test = file.readlines()

    with open(vectorizer, "rb") as file:
        vectorizer = pickle.load(file)
    X_test_tfidf = vectorizer.transform(X_test)

    with open(model, "rb") as file:
        model = pickle.load(file)
    predictions = model.predict(X_test_tfidf)

    with open(testy, "w") as file:
        for prediction in predictions:
            file.write(str(prediction) + "\n")
    


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train', action='store_true')
    group.add_argument('--predict', action='store_true')
    parser.add_argument('--trainx', help='File path to training inputs, type .txt')
    parser.add_argument('--trainy', help='File path to training outputs, type .CT')
    parser.add_argument('--devx', help='File path to development inputs, type .txt')
    parser.add_argument('--devy', help='File path to development outputs, type .CT')
    parser.add_argument('--model', default='model.pkl', help='File path to model file.', required=True)
    parser.add_argument('--vectorizer', default='vectorizer.pkl', help='File path to word vectorizer')
    parser.add_argument('--testx', help='File path to testing inputs, type .txt')
    parser.add_argument('--testy', help='File path to write testing output, type .CT')
    
    args = parser.parse_args()
    
    if args.train:
        train_mode(args.trainx, args.trainy, args.devx, args.devy, args.model, args.vectorizer)
    elif args.predict:
        predict_mode(args.model, args.vectorizer, args.testx, args.testy)

if __name__ == "__main__":
    main()