"""Predict the topic of Amharic text with a trained model.

    python predict.py "your Amharic text here"
"""
import sys

import joblib

from normalize import normalize

if __name__ == "__main__":
    model = joblib.load("amharic_clf.joblib")
    text = " ".join(sys.argv[1:]) or sys.stdin.read()
    print(model.predict([normalize(text)])[0])
