import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


def clean_resume(resume_text):
    """Lightweight text cleanup shared by training and inference."""
    resume_text = re.sub(r'http\S+\s*', ' ', str(resume_text))
    resume_text = re.sub('RT|cc', ' ', resume_text)
    resume_text = re.sub(r'#\S+', '', resume_text)
    resume_text = re.sub(r'@\S+', '  ', resume_text)

    punctuation = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    for punctuation_mark in punctuation:
        resume_text = resume_text.replace(punctuation_mark, ' ')

    resume_text = re.sub(r'[^\x00-\x7f]', r' ', resume_text)
    resume_text = re.sub(r'\s+', ' ', resume_text)
    return resume_text.strip()


def save_model(model, label_encoder):
    """Persist the trained classifier and label encoder for deployment."""
    models_dir = Path(__file__).resolve().parent
    models_dir.mkdir(parents=True, exist_ok=True)

    with open(models_dir / 'resume_classifier.pkl', 'wb') as f:
        pickle.dump(model, f)

    with open(models_dir / 'label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)

    print('Model saved successfully!')


def train_and_save_model():
    """Train a lightweight TF-IDF classifier and save it as a pickle."""
    print('Loading dataset...')
    app_dir = Path(__file__).resolve().parent.parent
    dataset_path = app_dir.parent / 'resume_dataset.csv'
    if not dataset_path.exists():
        print(f'Dataset not found at {dataset_path}')
        return 0.0

    df = pd.read_csv(dataset_path, encoding='utf-8')
    if 'Resume' not in df.columns or 'Category' not in df.columns:
        print('Dataset must contain Resume and Category columns')
        return 0.0

    print(f'Loaded {len(df)} resume records')
    print('Cleaning resume texts...')
    df['cleaned_resume'] = df['Resume'].fillna('').astype(str).apply(clean_resume)
    df = df[df['cleaned_resume'].str.strip() != ''].reset_index(drop=True)

    if df.empty:
        print('Dataset has no usable resume text')
        return 0.0

    X = df['cleaned_resume'].values
    y = df['Category'].astype(str).values

    label_encoder = LabelEncoder()
    label_encoder.fit(y)
    print(f'Found {len(label_encoder.classes_)} categories: {list(label_encoder.classes_)}')

    stratify_labels = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_labels,
    )

    print(f'Training set: {len(X_train)} samples')
    print(f'Test set: {len(X_test)} samples')

    # A small TF-IDF + Naive Bayes pipeline is fast to train and cheap to serve.
    model = Pipeline(
        steps=[
            ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)),
            ('clf', MultinomialNB()),
        ]
    )

    print('Training model...')
    model.fit(X_train, y_train)

    print('Evaluating model...')
    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    print(f'Model Accuracy: {accuracy:.4f}')

    print('\nPer-category test accuracy:')
    for class_name in np.unique(y_test):
        class_mask = y_test == class_name
        class_acc = float(np.mean(y_pred[class_mask] == y_test[class_mask]))
        print(f'- {class_name}: {class_acc:.4f} ({int(np.sum(class_mask))} samples)')

    print('Saving model...')
    save_model(model, label_encoder)
    return accuracy


if __name__ == '__main__':
    train_and_save_model()
