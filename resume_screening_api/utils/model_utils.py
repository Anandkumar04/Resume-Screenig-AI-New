import pickle
import numpy as np
import os
from sentence_transformers import SentenceTransformer

def load_model():
    """
    Load the trained model, embedding model, and label encoder
    
    Returns:
        tuple: (model, embedding_model, label_encoder)
    """
    model_path = 'models/resume_classifier.pkl'
    embedding_model_name_path = 'models/embedding_model_name.pkl'
    encoder_path = 'models/label_encoder.pkl'
    
    if not all(os.path.exists(path) for path in [model_path, embedding_model_name_path, encoder_path]):
        raise FileNotFoundError("Model files not found. Please train the model first.")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(embedding_model_name_path, 'rb') as f:
        embedding_model_name = pickle.load(f)
    embedding_model = SentenceTransformer(embedding_model_name)
        
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    
    return model, embedding_model, label_encoder

def predict_category(resume_text, model, embedding_model, label_encoder):
    """
    Predict the category of a resume
    
    Args:
        resume_text (str): Cleaned resume text
        model: Trained classifier model
        embedding_model: Loaded sentence-transformer model
        label_encoder: Fitted label encoder
    
    Returns:
        tuple: (predicted_category, confidence_score)
    """
    text_features = embedding_model.encode([resume_text], convert_to_numpy=True)
    
    # Make prediction
    prediction = model.predict(text_features)[0]
    prediction_proba = model.predict_proba(text_features)[0]
    
    # Get category name
    category = label_encoder.inverse_transform([prediction])[0]
    
    # Get confidence (max probability)
    confidence = np.max(prediction_proba)
    
    return category, confidence

def save_model(model, embedding_model_name, label_encoder):
    """
    Save the trained model, embedding model name, and label encoder
    
    Args:
        model: Trained classifier model
        embedding_model_name (str): sentence-transformer model identifier
        label_encoder: Fitted label encoder
    """
    os.makedirs('models', exist_ok=True)
    
    with open('models/resume_classifier.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('models/embedding_model_name.pkl', 'wb') as f:
        pickle.dump(embedding_model_name, f)
        
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print("Model saved successfully!")
