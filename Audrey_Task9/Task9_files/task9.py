import argparse
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils import shuffle
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
import pickle


def train_mode(trainx, trainy):
    with open(trainx, "r") as file:
        X_train = file.readlines()

    with open(trainy, "r") as file:
        y_train = file.readlines()
        y_train = [int(label.strip()) for label in y_train]

    X_train, y_train = shuffle(X_train, y_train, random_state=42)

    #vectorizing
    #vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    #vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3,9), min_df=4, max_df=0.9)
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 9), min_df=4, max_df=0.9, sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    with open("vectorizer.pkl", "wb") as file:
        pickle.dump(vectorizer, file)

    #fitting
    #best_model = LinearSVC(max_iter=10000, C=100)
    best_model = LinearSVC(max_iter=10000, C=10)
    best_model.fit(X_train_tfidf, y_train)

    with open("model.pkl", "wb") as file:
        pickle.dump(best_model, file)
    
    

def predict_mode(model, vectorizer, testx, testy):
    with open(testx, "r") as file:
        X_test = file.readlines()
    with open(testy, "r") as file:
        y_test = file.readlines()
        y_test = [int(label.strip()) for label in y_test]
    X_test, y_test = shuffle(X_test, y_test, random_state=42)

    with open(vectorizer, "rb") as file:
        vectorizer = pickle.load(file)
    X_test_tfidf = vectorizer.transform(X_test)

    with open(model, "rb") as file:
        model = pickle.load(file)
    predictions = model.predict(X_test_tfidf)

    with open("test.CT", "w") as file:
        for prediction in predictions:
            file.write(str(prediction) + "\n")
    print("F1 Score: ", f1_score(y_test, predictions, average="macro"))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train', action='store_true')
    group.add_argument('--predict', action='store_true')
    parser.add_argument('--trainx')
    parser.add_argument('--trainy')
    parser.add_argument('--model')
    parser.add_argument('--vectorizer')
    parser.add_argument('--testx')
    parser.add_argument('--testy')
    
    args = parser.parse_args()
    
    if args.train:
        train_mode(args.trainx, args.trainy)
    elif args.predict:
        predict_mode(args.model, args.vectorizer, args.testx, args.testy)

if __name__ == "__main__":
    main()