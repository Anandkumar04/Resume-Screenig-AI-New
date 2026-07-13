import pandas as pd
import numpy as np
import pickle
import re
from sentence_transformers import SentenceTransformer
import os

try:
    from models.simple_ml import EmbeddingCentroidClassifier, SimpleLabelEncoder
except ModuleNotFoundError:
    from simple_ml import EmbeddingCentroidClassifier, SimpleLabelEncoder

def clean_resume(resume_text):
    """Clean resume text by removing URLs, mentions, hashtags, punctuation, and extra whitespace."""
    resume_text = re.sub(r'http\S+\s*', ' ', resume_text)
    resume_text = re.sub('RT|cc', ' ', resume_text)
    resume_text = re.sub(r'#\S+', '', resume_text)
    resume_text = re.sub(r'@\S+', '  ', resume_text)
    # Remove punctuation
    punctuation = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    for p in punctuation:
        resume_text = resume_text.replace(p, ' ')
    resume_text = re.sub(r'[^\x00-\x7f]', r' ', resume_text) 
    resume_text = re.sub(r'\s+', ' ', resume_text)
    return resume_text.strip()

def save_model(model, embedding_model_name, label_encoder):
    """Save the trained model, embedding model name, and label encoder"""
    os.makedirs('models', exist_ok=True)
    
    with open('models/resume_classifier.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('models/embedding_model_name.pkl', 'wb') as f:
        pickle.dump(embedding_model_name, f)
        
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print("Model saved successfully!")

def stratified_train_test_split(X, y, test_size=0.2, random_state=42):
    """Simple stratified split without external ML dependencies."""
    rng = np.random.default_rng(random_state)
    train_indices = []
    test_indices = []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)

        if len(indices) < 2:
            train_indices.extend(indices.tolist())
            continue

        n_test = max(1, int(round(len(indices) * test_size)))
        n_test = min(n_test, len(indices) - 1)
        test_indices.extend(indices[:n_test].tolist())
        train_indices.extend(indices[n_test:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

def train_and_save_model():
    """
    Train the resume classification model and save it
    
    Returns:
        float: Model accuracy on test set
    """
    print("Loading dataset...")
    # Load the dataset - looking in parent directory
    dataset_path = os.path.join('..', 'resume_dataset.csv')
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        return 0.0
        
    df = pd.read_csv(dataset_path, encoding='utf-8')
    print(f"Loaded {len(df)} resume records")
    
    print("Cleaning resume texts...")
    # Clean resume texts
    df['cleaned_resume'] = df['Resume'].apply(clean_resume)
    
    print("Preparing features and labels...")
    # Prepare features and labels
    X = df['cleaned_resume'].values
    y = df['Category'].values
    
    # Encode labels
    label_encoder = SimpleLabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    print(f"Found {len(label_encoder.classes_)} categories: {label_encoder.classes_}")
    
    embedding_model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    print(f"Creating semantic embeddings with {embedding_model_name}...")
    embedding_model = SentenceTransformer(embedding_model_name)
    X_embeddings = embedding_model.encode(
        X.tolist(),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    
    print("Splitting data...")
    # Split data
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X_embeddings, y_encoded,
        test_size=0.2, 
        random_state=42,
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    print("Training model...")
    # Train model
    model = EmbeddingCentroidClassifier()
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = float(np.mean(y_test == y_pred))
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nPer-category test accuracy:")
    for class_id in np.unique(y_test):
        class_mask = y_test == class_id
        class_acc = float(np.mean(y_pred[class_mask] == y_test[class_mask]))
        class_name = label_encoder.inverse_transform([class_id])[0]
        print(f"- {class_name}: {class_acc:.4f} ({int(np.sum(class_mask))} samples)")
    
    print("Saving model...")
    # Save model, embedding model identifier, and label encoder
    save_model(model, embedding_model_name, label_encoder)
    
    return accuracy

if __name__ == "__main__":
    train_and_save_model()
