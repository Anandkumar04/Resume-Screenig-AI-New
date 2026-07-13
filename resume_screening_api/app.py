from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import os
import re
import numpy as np
from werkzeug.utils import secure_filename
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from datetime import datetime
import json
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv()

# Import PDF and document processing libraries
try:
    import PyPDF2
    PDF_SUPPORT = True
    print("✅ PyPDF2   successfully")
except ImportError as e:
    print(f"❌ PyPDF2 import failed: {e}")
    PDF_SUPPORT = False

try:
    import pdfplumber
    PDFPLUMBER_SUPPORT = True  
    print("✅ pdfplumber imported successfully")
except ImportError as e:
    print(f"❌ pdfplumber import failed: {e}")
    PDFPLUMBER_SUPPORT = False

try:
    from docx import Document
    DOC_SUPPORT = True
    print("✅ python-docx imported successfully")
except ImportError as e:
    print(f"❌ python-docx import failed: {e}")
    DOC_SUPPORT = False

# Check if we have any PDF support
if not PDF_SUPPORT and not PDFPLUMBER_SUPPORT:
    print("⚠️  WARNING: No PDF processing support available!")
else:
    print("✅ PDF processing libraries available")

# Download NLTK data if not already present
try:
    import nltk
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK data...")
    nltk.download('punkt')
    nltk.download('stopwords')

app = Flask(__name__)

# Production configuration
app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_CONTENT_LENGTH', '16777216'))  # 16MB default
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')

# Security settings for production
if os.getenv('FLASK_ENV') == 'production':
    app.config['SESSION_COOKIE_SECURE'] = True
    app.config['SESSION_COOKIE_HTTPONLY'] = True
    app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def extract_text_from_file(file_path, file_extension):
    """
    Extract text from different file types
    
    Args:
        file_path (str): Path to the file
        file_extension (str): File extension (e.g., '.pdf', '.txt', '.docx')
    
    Returns:
        str: Extracted text content
    """
    text = ""
    
    try:
        if file_extension.lower() == '.pdf':
            if not PDF_SUPPORT and not PDFPLUMBER_SUPPORT:
                raise Exception("PDF support not available. Please install PyPDF2 or pdfplumber.")
            
            # Try PyPDF2 first, then pdfplumber as fallback
            pdf_extracted = False
            
            if PDF_SUPPORT:
                try:
                    print("🔄 Attempting PDF extraction with PyPDF2...")
                    with open(file_path, 'rb') as file:
                        pdf_reader = PyPDF2.PdfReader(file)
                        for page_num in range(len(pdf_reader.pages)):
                            page = pdf_reader.pages[page_num]
                            page_text = page.extract_text()
                            if page_text.strip():  # Only add non-empty text
                                text += page_text + "\n"
                    
                    if text.strip():  # If we got some text
                        pdf_extracted = True
                        print("✅ PyPDF2 extraction successful")
                    else:
                        print("⚠️  PyPDF2 extracted empty text, trying pdfplumber...")
                        
                except Exception as pypdf_error:
                    print(f"⚠️  PyPDF2 failed: {pypdf_error}")
            
            # Try pdfplumber if PyPDF2 failed or wasn't available
            if not pdf_extracted and PDFPLUMBER_SUPPORT:
                try:
                    print("🔄 Attempting PDF extraction with pdfplumber...")
                    import pdfplumber
                    with pdfplumber.open(file_path) as pdf:
                        for page in pdf.pages:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + "\n"
                    print("✅ pdfplumber extraction successful")
                    pdf_extracted = True
                except Exception as plumber_error:
                    print(f"⚠️  pdfplumber failed: {plumber_error}")
            
            if not pdf_extracted:
                raise Exception("Failed to extract text from PDF with both PyPDF2 and pdfplumber")
                        
        elif file_extension.lower() in ['.docx', '.doc']:
            if not DOC_SUPPORT:
                raise Exception("Word document support not available. Please install python-docx.")
            
            # Use python-docx to extract text from Word documents
            try:
                doc = Document(file_path)
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
            except Exception as e:
                raise Exception(f"Error reading Word document: {str(e)}")
                        
        elif file_extension.lower() in ['.txt', '.text']:
            # Handle plain text files
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        text = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            
        # Note: .docx is handled in the previous branch ('.docx', '.doc') using python-docx
        # any other explicit extension handling can be added here in the future
            
        else:
            # Default: try to read as text file
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin-1') as f:
                    text = f.read()
    
    except Exception as e:
        raise Exception(f"Error extracting text from {file_extension} file: {str(e)}")
    
    if not text.strip():
        raise Exception(f"No text could be extracted from the {file_extension} file")
    
    return text.strip()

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

def extract_resume_text_from_request(req):
    """Extract resume text from JSON, form text, or uploaded files."""
    if req.is_json:
        payload = req.get_json(silent=True) or {}
        resume_text = str(payload.get('resume_text', '')).strip()
        if resume_text:
            return resume_text, None, None

    if req.form.get('resume_text'):
        return req.form.get('resume_text').strip(), None, None

    if 'resume_file' in req.files and req.files['resume_file'].filename:
        file = req.files['resume_file']
        if file.filename == '':
            return None, 'No file selected', 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            file_extension = os.path.splitext(filename)[1].lower()
            allowed_extensions = ['.pdf', '.txt', '.docx', '.doc']
            if file_extension not in allowed_extensions:
                os.remove(filepath)
                return (
                    None,
                    f'Unsupported file type: {file_extension}. Supported types: PDF, TXT, DOC, DOCX',
                    400,
                )

            resume_text = extract_text_from_file(filepath, file_extension)
            os.remove(filepath)
            return resume_text, None, None
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return None, f'Error reading file: {str(e)}', 400

    return None, 'No resume text or file provided. Please enter text or upload a file.', 400

def load_model():
    """Load the trained model, embedding model, and label encoder"""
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
    """Predict the category of a resume"""
    text_features = embedding_model.encode([resume_text], convert_to_numpy=True)
    
    # Make prediction
    prediction = model.predict(text_features)[0]
    prediction_proba = model.predict_proba(text_features)[0]
    
    # Get category name
    category = label_encoder.inverse_transform([prediction])[0]
    
    # Get confidence (max probability)
    confidence = np.max(prediction_proba)
    
    return category, confidence


def get_category_fallback(resume_text):
    """Fallback when ML model confidence is low

    Heuristic: look for known skill keywords and map to categories.
    Returns (category, confidence_float)
    """
    skills = {
         # Add ALL these keywords (or replace your list with this)
        'python': 'Software Engineering',
        'react': 'Software Engineering',
        'node': 'Software Engineering',
        'javascript': 'Software Engineering',
        'java': 'Software Engineering',
        'c++': 'Software Engineering',
        'golang': 'Software Engineering',
        'backend': 'Software Engineering',
        'frontend': 'Software Engineering',
        'full stack': 'Software Engineering',
        'developer': 'Software Engineering',
        'software': 'Software Engineering',
        'web': 'Software Engineering',
        'api': 'Software Engineering',
        'rest': 'Software Engineering',
        'rust': 'Software Engineering',
        'typescript': 'Software Engineering',
        'sql': 'Software Engineering',
        'postgres': 'Software Engineering',
        'mongodb': 'Software Engineering',
        'c#': 'Software Engineering',
        'dotnet': 'Software Engineering',
        'spring': 'Software Engineering',
        'django': 'Software Engineering',
        'flask': 'Software Engineering',
        'solidity': 'Blockchain',
        'web3': 'Blockchain',
        'ethereum': 'Blockchain',
        'smart contract': 'Blockchain',
        'tensorflow': 'Data Science',
        'pytorch': 'Data Science',
        'pandas': 'Data Science',
        'numpy': 'Data Science',
        'machine learning': 'Data Science',
        'spark': 'Data Science',
        'hadoop': 'Data Science',
        'keras': 'Data Science',
        'scipy': 'Data Science',
        'seaborn': 'Data Science',
        'aws': 'DevOps',
        'docker': 'DevOps',
        'kubernetes': 'DevOps',
        'azure': 'DevOps',
        'gcp': 'DevOps'
        , 'ci/cd': 'DevOps',
        'jenkins': 'DevOps',
        'terraform': 'DevOps',
        'ansible': 'DevOps',
        'helm': 'DevOps',
        'blockchain': 'Blockchain'
    }

    text_lower = (resume_text or '').lower()
    category_counts = {}
    matched_skills = []

    for skill, cat in skills.items():
        # match whole words to avoid accidental substrings
        if re.search(r"\b" + re.escape(skill) + r"\b", text_lower):
            category_counts[cat] = category_counts.get(cat, 0) + 1
            matched_skills.append(skill)

    if not category_counts:
        print("get_category_fallback: no matched skills")
        return None, 0.0

    # choose category with most matches
    best_cat = max(category_counts.items(), key=lambda x: x[1])[0]
    matches = category_counts.get(best_cat, 0)

    # derive a conservative confidence from number of matched skills
    # base confidence 0.35, +0.15 per match (capped at 0.9)
    confidence = min(0.90, 0.35 + 0.15 * matches)
    print(f"get_category_fallback matched_skills: {matched_skills} -> {best_cat} (conf={confidence:.2%})")

    return best_cat, float(confidence)

def build_resume_index():
    """Build in-memory semantic index of resumes for search endpoint."""
    dataset_path = '../resume_dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}; /search endpoint will be unavailable")
        return None, None

    df = pd.read_csv(dataset_path, encoding='utf-8')
    if 'Resume' not in df.columns:
        print("Dataset missing 'Resume' column; /search endpoint will be unavailable")
        return None, None

    df['cleaned_resume'] = df['Resume'].fillna('').astype(str).apply(clean_resume)
    df = df[df['cleaned_resume'].str.strip() != ''].reset_index(drop=True)
    if df.empty:
        print("Dataset has no usable resume text; /search endpoint will be unavailable")
        return None, None

    embeddings = embedding_model.encode(
        df['cleaned_resume'].tolist(),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    print(f"Loaded semantic resume index with {len(df)} resumes")
    return df, embeddings

try:
    from cohere_utils import generate_cohere_insight
except Exception:
    # If cohere_utils isn't available for any reason, provide a simple local fallback
    def generate_cohere_insight(cleaned_resume_text):
        # Basic fallback: return simple bullets extracted heuristically
        skills = []
        common_skills = ['python', 'sql', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'nlp', 'spark']
        text_lower = cleaned_resume_text.lower()
        for s in common_skills:
            if s in text_lower:
                skills.append(s)

        years = None
        m = re.search(r"(\d+)\+?\s+years", cleaned_resume_text.lower())
        if m:
            years = int(m.group(1))

        strengths = skills[:3]
        red_flags = []
        if 'contract' in text_lower and 'available' in text_lower:
            red_flags.append('Short-term contractor language')

        return {
            'top_3_skills': strengths,
            'experience_years': years,
            'strengths': strengths,
            'red_flags': red_flags,
            'raw_text_preview': cleaned_resume_text[:400]
        }

# Load the trained model and vectorizer on startup
try:
    model, embedding_model, label_encoder = load_model()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model, embedding_model, label_encoder = None, None, None

resume_index_df, resume_index_embeddings = (None, None)
if embedding_model is not None:
    resume_index_df, resume_index_embeddings = build_resume_index()

@app.route('/')
def index():
    """Main page with resume upload form"""
    return render_template('index.html')

@app.route('/test-page')
def test_page():
    """Test page for debugging"""
    return render_template('test.html')

@app.route('/test', methods=['GET', 'POST'])
def test():
    """Test endpoint to debug issues"""
    if request.method == 'GET':
        return jsonify({'message': 'Test endpoint is working', 'method': 'GET'})
    else:
        return jsonify({
            'message': 'Test endpoint is working', 
            'method': 'POST',
            'form_data': dict(request.form),
            'files': list(request.files.keys())
        })


@app.route('/health')
def health():
    """Health endpoint to quickly check application status and model readiness."""
    status = {
        'app': 'ok',
        'model_loaded': bool(model and embedding_model and label_encoder),
        'search_index_ready': bool(resume_index_df is not None and resume_index_embeddings is not None),
    }
    return jsonify(status)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for resume classification"""
    print(f"=== PREDICT REQUEST START ===")
    print(f"Request method: {request.method}")
    print(f"Content type: {request.content_type}")
    print(f"Form keys: {list(request.form.keys())}")
    print(f"Files keys: {list(request.files.keys())}")
    
    try:
        resume_text, error, status_code = extract_resume_text_from_request(request)
        if error:
            print(error)
            return jsonify({'error': error}), status_code

        if not resume_text.strip():
            print("Resume text is empty")
            return jsonify({'error': 'Resume text is empty'}), 400

        if not model or not embedding_model or not label_encoder:
            print("Model components not loaded")
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

        print("Starting text cleaning...")
        # Clean the resume text
        cleaned_text = clean_resume(resume_text)
        print(f"Text cleaned, length: {len(cleaned_text)}")
        
        if not cleaned_text.strip():
            print("Cleaned text is empty")
            return jsonify({'error': 'Resume text is empty after cleaning'}), 400
        
        print("Making prediction...")
        # Make prediction
        category, probability = predict_category(cleaned_text, model, embedding_model, label_encoder)
        print(f"Prediction successful: {category} ({probability:.2%})")

        fallback_used = False
        # If model confidence is low (<20%), use heuristic fallback
        try:
            try:
                prob_float = float(probability) if probability is not None else None
            except Exception:
                prob_float = None

            if prob_float is None or prob_float < 0.20:
                fb_cat, fb_conf = get_category_fallback(cleaned_text)
                # Use fallback only when it improves confidence
                if fb_cat and fb_conf and (prob_float is None or fb_conf > prob_float):
                    print(f"Low confidence ({prob_float}); using fallback category {fb_cat} ({fb_conf:.2%})")
                    category = fb_cat
                    probability = fb_conf
                    fallback_used = True
        except Exception as e:
            print(f"Fallback category check failed: {e}")

        result = {
            'category': category,
            'confidence': f"{probability:.2%}",
            'confidence_raw': float(probability) if probability is not None else None,
            'fallback_used': fallback_used,
            'cleaned_text_preview': cleaned_text[:200] + "..." if len(cleaned_text) > 200 else cleaned_text
        }
        print(f"Returning result: {result}")
        return jsonify(result)

    except Exception as e:
        print(f"Exception in predict endpoint: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/insights', methods=['POST'])
def insights():
    """Generate LLM insight on why the candidate fits Data Science."""
    try:
        resume_text, error, status_code = extract_resume_text_from_request(request)
        if error:
            return jsonify({'error': error}), status_code

        cleaned_text = clean_resume(resume_text)
        if not cleaned_text:
            return jsonify({'error': 'Resume text is empty after cleaning'}), 400

        insight = generate_cohere_insight(cleaned_text)
        return jsonify({'insights': insight})
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Accept multiple resume files and return predictions for all."""
    try:
        if not model or not embedding_model or not label_encoder:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

        files = request.files.getlist('resume_files') or []
        # Also accept single-file field 'resume_file' for backward compatibility
        if not files and 'resume_file' in request.files:
            files = request.files.getlist('resume_file')

        results = []
        for f in files:
            filename = secure_filename(f.filename) if f and f.filename else 'unknown'
            if not f or not f.filename:
                continue
            tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"_batch_{filename}")
            f.save(tmp_path)
            try:
                ext = os.path.splitext(filename)[1].lower()
                cleaned = clean_resume(extract_text_from_file(tmp_path, ext))
            except Exception as e:
                cleaned = None
                results.append({'filename': filename, 'error': str(e)})
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                continue

            if not cleaned:
                results.append({'filename': filename, 'error': 'Empty after cleaning'})
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                continue

            category, confidence = predict_category(cleaned, model, embedding_model, label_encoder)

            # compute match score against resume index if available
            match_score = None
            try:
                if resume_index_embeddings is not None:
                    q_emb = embedding_model.encode([cleaned], convert_to_numpy=True, normalize_embeddings=True)
                    sims = cosine_similarity(q_emb, resume_index_embeddings)[0]
                    match_score = float(np.max(sims))
            except Exception:
                match_score = None

            results.append({
                'filename': filename,
                'category': category,
                'confidence': f"{confidence:.2%}",
                'match_score': match_score,
                'cleaned_text_preview': cleaned[:300] if cleaned else None,
            })

            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return jsonify({'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/dashboard')
def dashboard():
    """Simple dashboard with totals, category distribution and recent uploads."""
    uploads_dir = Path(app.config['UPLOAD_FOLDER'])
    uploads_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for p in uploads_dir.iterdir():
        if p.is_file() and not p.name.startswith('_batch_'):
            stat = p.stat()
            files.append({'filename': p.name, 'mtime': stat.st_mtime})

    total_count = len(files)
    recent = sorted(files, key=lambda x: x['mtime'], reverse=True)[:5]
    recent_display = [{'filename': r['filename'], 'uploaded_at': datetime.fromtimestamp(r['mtime']).isoformat()} for r in recent]

    # Category distribution: try to use model to classify files in uploads, otherwise fall back to dataset
    category_counts = {}
    try:
        if model and embedding_model and label_encoder and total_count > 0:
            for p in files:
                try:
                    path = uploads_dir / p['filename']
                    ext = path.suffix.lower()
                    txt = clean_resume(extract_text_from_file(str(path), ext))
                    cat, _ = predict_category(txt, model, embedding_model, label_encoder)
                    category_counts[cat] = category_counts.get(cat, 0) + 1
                except Exception:
                    continue
        else:
            # Fallback: read categories from dataset
            ds_path = Path('..') / 'resume_dataset.csv'
            if ds_path.exists():
                df = pd.read_csv(ds_path)
                if 'Category' in df.columns:
                    vals = df['Category'].value_counts().to_dict()
                    category_counts = {k: int(v) for k, v in vals.items()}
    except Exception:
        category_counts = {}

    return render_template('dashboard.html', total_count=total_count, category_counts=category_counts, recent_uploads=recent_display)

@app.route('/search', methods=['POST'])
def search_resumes():
    """Return top matching resumes for a given job description using cosine similarity."""
    try:
        payload = request.get_json(silent=True) or {}
        job_description = str(payload.get('job_description') or payload.get('query') or '').strip()
        top_k = int(payload.get('top_k', 3))
        top_k = max(1, min(top_k, 10))

        if not job_description:
            return jsonify({'error': 'Please provide job_description in JSON body'}), 400

        if embedding_model is None:
            return jsonify({'error': 'Embedding model not loaded. Please train/setup first.'}), 500

        global resume_index_df, resume_index_embeddings
        if resume_index_df is None or resume_index_embeddings is None:
            resume_index_df, resume_index_embeddings = build_resume_index()

        if resume_index_df is None or resume_index_embeddings is None:
            return jsonify({'error': 'Resume index is unavailable. Check dataset and model setup.'}), 500

        query_embedding = embedding_model.encode(
            [clean_resume(job_description)],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        similarities = cosine_similarity(query_embedding, resume_index_embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]

        matches = []
        for rank, idx in enumerate(top_indices, start=1):
            row = resume_index_df.iloc[int(idx)]
            preview = row['cleaned_resume'][:240]
            if len(row['cleaned_resume']) > 240:
                preview += '...'

            matches.append({
                'rank': rank,
                'category': row.get('Category', 'Unknown'),
                'score': round(float(similarities[int(idx)]), 4),
                'resume_preview': preview,
            })

        return jsonify({
            'query': job_description,
            'top_k': top_k,
            'matches': matches,
        })
    except ValueError:
        return jsonify({'error': 'top_k must be a valid integer'}), 400
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/api/categories')
def get_categories():
    """Get all available categories"""
    try:
        # Read the dataset to get categories
        df = pd.read_csv('../resume_dataset.csv')
        categories = df['Category'].unique().tolist()
        return jsonify({'categories': categories})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train', methods=['POST'])
def train_model():
    """API endpoint to retrain the model"""
    try:
        import subprocess
        result = subprocess.run(['python', 'models/train_model.py'], 
                              capture_output=True, text=True, cwd='.')
        if result.returncode == 0:
            # Reload the model
            global model, embedding_model, label_encoder, resume_index_df, resume_index_embeddings
            model, embedding_model, label_encoder = load_model()
            resume_index_df, resume_index_embeddings = build_resume_index()
            return jsonify({
                'message': 'Model trained successfully!',
                'output': result.stdout
            })
        else:
            return jsonify({'error': f'Training failed: {result.stderr}'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/about')
def about():
    """About page with project information"""
    return render_template('about.html')

if __name__ == '__main__':
    # Development mode
    app.run(debug=True, host='127.0.0.1', port=5000)