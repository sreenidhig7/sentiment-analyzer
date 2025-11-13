import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import time

import tkinter as tk
from tkinter import messagebox

#dataset loading and cleaning

def data_load():
    path=input("Add the path of your CSV").strip()
    path=''.join(ch for ch in path if ch.isprintable())
    try:
        try:
            df=pd.read_csv(path)
        except UnicodeDecodeError:
            df=pd.read_csv(path, encoding="cp125")
        df['Text'] = df['Text'].str.lower().str.replace(r'[^\w\s]', '', regex=True)     
        df.columns=df.columns.str.strip()
        if not {'Text','Emotion'}.issubset(df.columns):

            print("❌ Need columns 'Text' & 'Emotion'.")

            return None

        print("✅ Loaded:", df.shape, "sample:\n", df.head(2))

        return df
    except Exception as e:
        print("Load Error")
        return None
def explore_dataset(df):
    print("\n📊 Counts:\n", df['Emotion'].value_counts())
    df['Len'] = df["Text"].str.len()
    print("\n✏️ Avg length:\n", df.groupby('Emotion')['Len'].mean())

    df('Emotion').value_counts().plot(kind='bar')
    plt.title("Emotion Distribution")
    plt.xlabel("Emotion")
    plt.ylabel("Count")
    plt.show()

def split_data(df):
    x_train, x_test, y_train, y_test = train_test_split(df["Text"], df["Emotion"], test_size = 0.2, random_state = 42)
    vect = TfidfVectorizer(ngram_range=(1,2), stop_words='english', max_df=0.9, min_df=2)
    X_train_vec = vect.fit_transform(x_train)

    X_test_vec  = vect.transform(x_test)

    print(f"\n✅ Vectorized: {X_train_vec.shape}")

    return X_train_vec, X_test_vec, y_train, y_test, vect

def train_models(X_train_vec, y_train):
    nb = MultinomialNB(alpha=0.7)
    t1=time.time()
    nb.fit(X_train_vec, y_train)
    print(f"✅ NB trained in {time.time()-t1:.2f}s")
    lr = LogisticRegression(max_iter=200)
    t2= time.time()
    lr.fit(X_train_vec, y_train)
    print(f"✅ NB trained in {time.time()-t2:.2f}s")
    return lr, nb

def result(lr, nb, X_test_vec, y_test):
    def report(name, model):
        preds=model.predict(X_test_vec)
        acc=accuracy_score(y_test, preds)

        print(f"\n🔎 {name} Acc: {acc:.2f}")
        print(confusion_matrix(y_test, preds))

    report(nb, "Naive Bayes") 
    report(lr, "Logistic Regression")   
    proba_nb = nb.predict_proba(X_test_vec)
    proba_lr = lr.predict_proba(X_test_vec)
    proba_avg= (proba_nb + proba_lr)/2
    y_ens = nb.classes_[proba_avg.argmax(axis=1)]
    acc_e = accuracy_score(y_test, y_ens)
    print(f"\n🔎 Ensemble Acc: {acc_e:.2f}")
    print(confusion_matrix(y_test, y_ens))
 
 



 
 