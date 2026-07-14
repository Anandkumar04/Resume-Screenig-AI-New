import pickle
import os
import numpy as np

def load_model():
    """
    Load the trained scikit-learn model and label encoder
    
    Returns:
        tuple: (model, label_encoder)
    """
    model_path = 'models/resume_classifier.pkl'
    encoder_path = 'models/label_encoder.pkl'
    
    if not all(os.path.exists(path) for path in [model_path, encoder_path]):
        raise FileNotFoundError("Model files not found. Please train the model first.")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    
    return model, label_encoder

def predict_category(resume_text, model, label_encoder=None):
    """
    Predict the category of a resume
    
    Args:
        resume_text (str): Cleaned resume text
        model: Trained scikit-learn classifier model
        label_encoder: Optional fitted label encoder for backwards compatibility
    
    Returns:
        tuple: (predicted_category, confidence_score)
    """
    prediction = model.predict([resume_text])[0]
    if hasattr(model, 'predict_proba'):
        prediction_proba = model.predict_proba([resume_text])[0]
        confidence = float(max(prediction_proba))
    else:
        confidence = 1.0

    category = prediction
    if label_encoder is not None and isinstance(prediction, (int, np.integer)):
        category = label_encoder.inverse_transform([prediction])[0]

    return category, confidence

def save_model(model, label_encoder):
    """
    Save the trained model and label encoder
    
    Args:
        model: Trained classifier model
        label_encoder: Fitted label encoder
    """
    os.makedirs('models', exist_ok=True)
    
    with open('models/resume_classifier.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print("Model saved successfully!")
