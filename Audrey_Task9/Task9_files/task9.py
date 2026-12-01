import argparse
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils import shuffle
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score


def train_mode(trainx, trainy):
    with open(trainx, "r") as file:
        X_train = file.readlines()

    with open(trainy, "r") as file:
        y_train = file.readlines()
        y_train = [int(label.strip()) for label in y_train]

    X_train, y_train = shuffle(X_train, y_train, random_state=42)

    #vectorizing
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)

    #fitting
    best_model = LinearSVC(max_iter=10000, C=100)
    best_model.fit(X_train_tfidf, y_train)

    return best_model, vectorizer

def predict_mode(model, vectorizer, testx, testy):
    with open(testx, "r") as file:
        X_test = file.readlines()
    with open(testy, "r") as file:
        y_test = file.readlines()
        y_test = [int(label.strip()) for label in y_test]
    X_test, y_test = shuffle(X_test, y_test, random_state=42)

    X_test_tfidf = vectorizer.transform(X_test)

    predictions = model.predict(X_test_tfidf)

    with open("test.CT", "w") as file:
        for prediction in predictions:
            file.write(str(prediction) + "\n")
    print("F1 Score: ", f1_score(y_test, predictions, average="macro"))
    for num in range(10, 20):
        print(predictions[num], " ", y_test[num])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trainx')
    parser.add_argument('--trainy')
    parser.add_argument('--testx')
    parser.add_argument('--testy')
    args = parser.parse_args()

    model = None
    vectorizer = None
    
    model, vectorizer = train_mode(args.trainx, args.trainy)
    
    predict_mode(model, vectorizer, args.testx, args.testy)

if __name__ == "__main__":
    main()