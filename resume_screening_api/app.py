from flask import Flask, render_template, request, jsonify
import os
import re
import sys
import pickle
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from werkzeug.utils import secure_filename

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv()

# Optional document parsers are kept because they are lightweight and useful for a portfolio app.
try:
    import PyPDF2
    PDF_SUPPORT = True
    print('✅ PyPDF2 successfully imported')
except ImportError as e:
    print(f'❌ PyPDF2 import failed: {e}')
    PDF_SUPPORT = False

try:
    import pdfplumber
    PDFPLUMBER_SUPPORT = True
    print('✅ pdfplumber successfully imported')
except ImportError as e:
    print(f'❌ pdfplumber import failed: {e}')
    PDFPLUMBER_SUPPORT = False

try:
    from docx import Document
    DOC_SUPPORT = True
    print('✅ python-docx successfully imported')
except ImportError as e:
    print(f'❌ python-docx import failed: {e}')
    DOC_SUPPORT = False

if not PDF_SUPPORT and not PDFPLUMBER_SUPPORT:
    print('⚠️  WARNING: No PDF processing support available!')
else:
    print('✅ PDF processing libraries available')

# Do not download NLTK data at startup. That keeps Render from spending time and memory before Flask binds the port.
try:
    import nltk
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    print('⚠️  NLTK data not found; startup download skipped to keep the app lightweight.')

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_CONTENT_LENGTH', '16777216'))
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')

if os.getenv('FLASK_ENV') == 'production':
    app.config['SESSION_COOKIE_SECURE'] = True
    app.config['SESSION_COOKIE_HTTPONLY'] = True
    app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


def extract_text_from_file(file_path, file_extension):
    """Extract text from PDF, DOC/DOCX, or plain text files."""
    text = ''

    try:
        if file_extension.lower() == '.pdf':
            if not PDF_SUPPORT and not PDFPLUMBER_SUPPORT:
                raise Exception('PDF support not available. Please install PyPDF2 or pdfplumber.')

            pdf_extracted = False

            if PDF_SUPPORT:
                try:
                    with open(file_path, 'rb') as file:
                        pdf_reader = PyPDF2.PdfReader(file)
                        for page_num in range(len(pdf_reader.pages)):
                            page = pdf_reader.pages[page_num]
                            page_text = page.extract_text()
                            if page_text and page_text.strip():
                                text += page_text + '\n'
                    if text.strip():
                        pdf_extracted = True
                    else:
                        print('⚠️  PyPDF2 extracted empty text, trying pdfplumber...')
                except Exception as pypdf_error:
                    print(f'⚠️  PyPDF2 failed: {pypdf_error}')

            if not pdf_extracted and PDFPLUMBER_SUPPORT:
                try:
                    with pdfplumber.open(file_path) as pdf:
                        for page in pdf.pages:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + '\n'
                    pdf_extracted = True
                except Exception as plumber_error:
                    print(f'⚠️  pdfplumber failed: {plumber_error}')

            if not pdf_extracted:
                raise Exception('Failed to extract text from PDF with both PyPDF2 and pdfplumber')

        elif file_extension.lower() in ['.docx', '.doc']:
            if not DOC_SUPPORT:
                raise Exception('Word document support not available. Please install python-docx.')

            doc = Document(file_path)
            for paragraph in doc.paragraphs:
                text += paragraph.text + '\n'

        elif file_extension.lower() in ['.txt', '.text']:
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        text = f.read()
                    break
                except UnicodeDecodeError:
                    continue
        else:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin-1') as f:
                    text = f.read()
    except Exception as e:
        raise Exception(f'Error extracting text from {file_extension} file: {str(e)}')

    if not text.strip():
        raise Exception(f'No text could be extracted from the {file_extension} file')

    return text.strip()


def clean_resume(resume_text):
    """Normalize resume text for both classification and keyword search."""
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
                return None, f'Unsupported file type: {file_extension}. Supported types: PDF, TXT, DOC, DOCX', 400

            resume_text = extract_text_from_file(filepath, file_extension)
            os.remove(filepath)
            return resume_text, None, None
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return None, f'Error reading file: {str(e)}', 400

    return None, 'No resume text or file provided. Please enter text or upload a file.', 400


def load_model():
    """Load the trained scikit-learn classifier lazily."""
    model_path = 'models/resume_classifier.pkl'
    if not os.path.exists(model_path):
        raise FileNotFoundError('Model files not found. Please train the model first.')

    with open(model_path, 'rb') as f:
        return pickle.load(f)


# Lazy caches keep Render's free-tier startup lean.
_model = None
_search_index_df = None
_model_lock = threading.Lock()
_search_index_lock = threading.Lock()


def get_model():
    """Load and cache the classifier on the first request."""
    global _model
    if _model is not None:
        return _model

    with _model_lock:
        if _model is None:
            try:
                _model = load_model()
                print('Model loaded successfully!')
            except Exception as exc:
                _model = None
                raise RuntimeError(f'Model loading failed: {exc}') from exc

    return _model


def _reset_cached_resources():
    """Clear lazy-loaded runtime objects after retraining."""
    global _model, _search_index_df
    _model = None
    _search_index_df = None


def predict_category(resume_text, model):
    """Predict the category of a resume using the saved scikit-learn model."""
    prediction = model.predict([resume_text])[0]
    if hasattr(model, 'predict_proba'):
        prediction_proba = model.predict_proba([resume_text])[0]
        confidence = float(np.max(prediction_proba))
    else:
        confidence = 1.0
    return prediction, confidence


def get_category_fallback(resume_text):
    """Fallback when ML model confidence is low.

    Heuristic: look for known skill keywords and map to categories.
    Returns (category, confidence_float)
    """
    skills = {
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
        'gcp': 'DevOps',
        'ci/cd': 'DevOps',
        'jenkins': 'DevOps',
        'terraform': 'DevOps',
        'ansible': 'DevOps',
        'helm': 'DevOps',
        'blockchain': 'Blockchain',
    }

    text_lower = (resume_text or '').lower()
    category_counts = {}
    matched_skills = []

    for skill, category in skills.items():
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            category_counts[category] = category_counts.get(category, 0) + 1
            matched_skills.append(skill)

    if not category_counts:
        return None, 0.0

    best_category = max(category_counts.items(), key=lambda item: item[1])[0]
    matches = category_counts.get(best_category, 0)
    confidence = min(0.90, 0.35 + 0.15 * matches)
    print(f'get_category_fallback matched_skills: {matched_skills} -> {best_category} (conf={confidence:.2%})')
    return best_category, float(confidence)


def _tokenize_for_search(text):
    """Tokenize cleaned text for lightweight keyword search."""
    cleaned = clean_resume(text).lower()
    tokens = re.findall(r'[a-z0-9+#.-]+', cleaned)
    stop_words = set(ENGLISH_STOP_WORDS)
    return [token for token in tokens if token not in stop_words and len(token) > 1]


def get_search_index():
    """Load and cache the cleaned resume dataset for keyword search."""
    global _search_index_df

    if _search_index_df is not None:
        return _search_index_df

    with _search_index_lock:
        if _search_index_df is None:
            dataset_path = Path('..') / 'resume_dataset.csv'
            if not dataset_path.exists():
                print(f'Dataset not found at {dataset_path}; /search endpoint will be unavailable')
                return None

            df = pd.read_csv(dataset_path, encoding='utf-8')
            if 'Resume' not in df.columns:
                print("Dataset missing 'Resume' column; /search endpoint will be unavailable")
                return None

            df['cleaned_resume'] = df['Resume'].fillna('').astype(str).apply(clean_resume)
            df = df[df['cleaned_resume'].str.strip() != ''].reset_index(drop=True)
            if df.empty:
                print('Dataset has no usable resume text; /search endpoint will be unavailable')
                return None

            keep_columns = [col for col in ['Category', 'Resume', 'cleaned_resume'] if col in df.columns]
            _search_index_df = df[keep_columns].copy()

    return _search_index_df


def score_resume_search(query_terms, resume_text):
    """Score a resume by keyword overlap with the query."""
    if not query_terms:
        return 0.0

    resume_terms = Counter(_tokenize_for_search(resume_text))
    overlap = sum(1 for term in set(query_terms) if term in resume_terms)
    score = overlap / max(1, len(set(query_terms)))

    resume_lower = clean_resume(resume_text).lower()
    query_phrase = ' '.join(query_terms[:2])
    if query_phrase and query_phrase in resume_lower:
        score += 0.15

    return round(min(score, 1.0), 4)


try:
    from cohere_utils import generate_cohere_insight
except Exception:
    # Keep insights lightweight even when Cohere is unavailable.
    def generate_cohere_insight(cleaned_resume_text):
        skills = []
        common_skills = ['python', 'sql', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'nlp', 'spark']
        text_lower = cleaned_resume_text.lower()
        for skill in common_skills:
            if skill in text_lower:
                skills.append(skill)

        years = None
        m = re.search(r'(\d+)\+?\s+years', cleaned_resume_text.lower())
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
            'raw_text_preview': cleaned_resume_text[:400],
        }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/test-page')
def test_page():
    return render_template('test.html')


@app.route('/test', methods=['GET', 'POST'])
def test():
    if request.method == 'GET':
        return jsonify({'message': 'Test endpoint is working', 'method': 'GET'})

    return jsonify({
        'message': 'Test endpoint is working',
        'method': 'POST',
        'form_data': dict(request.form),
        'files': list(request.files.keys()),
    })


@app.route('/health')
def health():
    """Health endpoint that stays cheap before the model loads."""
    return jsonify({
        'app': 'ok',
        'model_loaded': bool(_model is not None),
        'search_index_ready': bool(_search_index_df is not None),
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Resume classification endpoint."""
    try:
        resume_text, error, status_code = extract_resume_text_from_request(request)
        if error:
            return jsonify({'error': error}), status_code

        if not resume_text.strip():
            return jsonify({'error': 'Resume text is empty'}), 400

        try:
            model = get_model()
        except Exception as exc:
            print(f'Model components not loaded: {exc}')
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

        cleaned_text = clean_resume(resume_text)
        if not cleaned_text.strip():
            return jsonify({'error': 'Resume text is empty after cleaning'}), 400

        category, probability = predict_category(cleaned_text, model)

        fallback_used = False
        try:
            prob_float = float(probability) if probability is not None else None
            if prob_float is None or prob_float < 0.20:
                fb_cat, fb_conf = get_category_fallback(cleaned_text)
                if fb_cat and fb_conf and (prob_float is None or fb_conf > prob_float):
                    category = fb_cat
                    probability = fb_conf
                    fallback_used = True
        except Exception as e:
            print(f'Fallback category check failed: {e}')

        result = {
            'category': category,
            'confidence': f'{probability:.2%}',
            'confidence_raw': float(probability) if probability is not None else None,
            'fallback_used': fallback_used,
            'cleaned_text_preview': cleaned_text[:200] + '...' if len(cleaned_text) > 200 else cleaned_text,
        }
        return jsonify(result)
    except Exception as e:
        print(f'Exception in predict endpoint: {e}')
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/insights', methods=['POST'])
def insights():
    """Generate a lightweight insight summary for a resume."""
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
    """Predict multiple resumes in one request."""
    try:
        try:
            model = get_model()
        except Exception:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

        files = request.files.getlist('resume_files') or []
        if not files and 'resume_file' in request.files:
            files = request.files.getlist('resume_file')

        results = []
        for f in files:
            filename = secure_filename(f.filename) if f and f.filename else 'unknown'
            if not f or not f.filename:
                continue

            tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], f'_batch_{filename}')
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

            category, confidence = predict_category(cleaned, model)
            results.append({
                'filename': filename,
                'category': category,
                'confidence': f'{confidence:.2%}',
                'match_score': None,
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
    for path in uploads_dir.iterdir():
        if path.is_file() and not path.name.startswith('_batch_'):
            stat = path.stat()
            files.append({'filename': path.name, 'mtime': stat.st_mtime})

    total_count = len(files)
    recent = sorted(files, key=lambda item: item['mtime'], reverse=True)[:5]
    recent_display = [{'filename': item['filename'], 'uploaded_at': datetime.fromtimestamp(item['mtime']).isoformat()} for item in recent]

    category_counts = {}
    try:
        if _model is not None and total_count > 0:
            for file_info in files:
                try:
                    path = uploads_dir / file_info['filename']
                    ext = path.suffix.lower()
                    txt = clean_resume(extract_text_from_file(str(path), ext))
                    cat, _ = predict_category(txt, _model)
                    category_counts[cat] = category_counts.get(cat, 0) + 1
                except Exception:
                    continue
        else:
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
    """Return top matching resumes using keyword overlap instead of embeddings."""
    try:
        payload = request.get_json(silent=True) or {}
        job_description = str(payload.get('job_description') or payload.get('query') or '').strip()
        top_k = int(payload.get('top_k', 3))
        top_k = max(1, min(top_k, 10))

        if not job_description:
            return jsonify({'error': 'Please provide job_description in JSON body'}), 400

        resume_index_df = get_search_index()
        if resume_index_df is None:
            return jsonify({'error': 'Resume index is unavailable. Check dataset and model setup.'}), 500

        query_terms = _tokenize_for_search(job_description)
        if not query_terms:
            return jsonify({'error': 'Please provide a more specific job_description'}), 400

        scored_rows = []
        for idx, row in resume_index_df.iterrows():
            score = score_resume_search(query_terms, row['cleaned_resume'])
            if score > 0:
                scored_rows.append((idx, score))

        scored_rows.sort(key=lambda item: item[1], reverse=True)
        top_rows = scored_rows[:top_k]

        matches = []
        for rank, (idx, score) in enumerate(top_rows, start=1):
            row = resume_index_df.iloc[int(idx)]
            preview = row['cleaned_resume'][:240]
            if len(row['cleaned_resume']) > 240:
                preview += '...'

            matches.append({
                'rank': rank,
                'category': row.get('Category', 'Unknown'),
                'score': score,
                'resume_preview': preview,
            })

        return jsonify({'query': job_description, 'top_k': top_k, 'matches': matches})
    except ValueError:
        return jsonify({'error': 'top_k must be a valid integer'}), 400
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/api/categories')
def get_categories():
    """Get all available categories from the dataset."""
    try:
        df = pd.read_csv('../resume_dataset.csv')
        categories = df['Category'].unique().tolist()
        return jsonify({'categories': categories})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/train', methods=['POST'])
def train_model():
    """Trigger retraining and clear the in-memory cache."""
    try:
        import subprocess
        result = subprocess.run([sys.executable, 'models/train_model.py'], capture_output=True, text=True, cwd='.')
        if result.returncode == 0:
            _reset_cached_resources()
            return jsonify({'message': 'Model trained successfully!', 'output': result.stdout})
        return jsonify({'error': f'Training failed: {result.stderr}'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
