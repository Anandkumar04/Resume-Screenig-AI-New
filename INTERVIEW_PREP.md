# Resume Screening AI — Interview Cheat Sheet

> Print this page. Read it once before the interview. Practice the mock Q&A out loud.

---

## Elevator Pitch (30 seconds)

"I built a **Resume Screening AI** web app that automates first-level resume classification for recruiters. Users upload or paste a resume in PDF, DOCX, or TXT format, and the system predicts the **job category** — such as Data Science, Java Developer, or DevOps — along with a **confidence score**. It also extracts **skill insights** and supports **job-description matching** against a resume database. I used **Python, Flask, scikit-learn, and NLP**, with a hybrid ML + keyword fallback approach for reliable results on a small dataset."

---

## Problem → Solution → Impact

| | |
|---|---|
| **Problem** | Recruiters manually screen hundreds of resumes per role — slow and inconsistent |
| **Solution** | ML-powered web app: upload resume → auto-classify → show insights + search matches |
| **Impact** | Reduces manual screening from hours to seconds for initial filtering |

---

## Tech Stack (One Line Each)

- **Backend:** Flask (Python REST API)
- **ML:** scikit-learn — TF-IDF + Multinomial Naive Bayes pipeline
- **NLP:** Regex cleaning, English stop words, unigram + bigram features
- **Files:** PyPDF2 + pdfplumber (PDF), python-docx (Word)
- **AI Insights:** Cohere API (optional) with local fallback
- **Frontend:** HTML, Bootstrap, JavaScript
- **Deploy:** Gunicorn + WSGI + Procfile (Render / Heroku ready)

---

## ML Pipeline (Draw This on Whiteboard)

```
Resume Text
    ↓
Text Extraction (PDF/DOCX/TXT)
    ↓
Preprocessing (remove URLs, punctuation, special chars)
    ↓
TF-IDF Vectorization (5000 features, 1-2 grams)
    ↓
Naive Bayes Classifier
    ↓
Confidence Check ──(< 20%)──→ Keyword Fallback
    ↓
Category + Confidence → JSON Response → UI
```

---

## Key Numbers (Be Honest — Interviewers Respect This)

| Metric | Value |
|--------|-------|
| Dataset size | ~169 labeled resumes |
| Categories | 25 (Data Science, Java Developer, DevOps, HR, etc.) |
| Train/test split | 80% / 20% (stratified) |
| Test accuracy | ~35% (small data + many classes) |
| Hybrid fallback | Triggers when ML confidence < 20% |
| Model artifact | `resume_classifier.pkl` (~2.1 MB) |

**If asked about accuracy:** "35% on test set is expected with 25 classes and limited samples. I added a keyword fallback so predictions stay useful in practice. With more data or BERT embeddings, accuracy would improve significantly."

---

## API Endpoints (Know These)

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/predict` | POST | Classify single resume (text or file) |
| `/insights` | POST | Extract skills, experience, red flags |
| `/search` | POST | Match job description to resume database |
| `/dashboard` | GET | Category stats + recent uploads |
| `/train` | POST | Retrain model from dataset |
| `/health` | GET | Deployment health check |

---

## 5 Design Decisions (Say These Confidently)

1. **Lazy model loading** — Model loads on first request, not startup (fast cold starts on free hosting)
2. **Hybrid ML + rules** — Keyword fallback when confidence is low
3. **Dual PDF parsers** — PyPDF2 first, pdfplumber as backup
4. **Graceful degradation** — Works without Cohere API key (local skill extraction)
5. **Same preprocessing in train & inference** — Prevents train/serve mismatch

---

## Demo Script (2 Minutes)

1. Open `http://127.0.0.1:5000`
2. Paste: *"Python developer, 5 years, Django, Flask, pandas, TensorFlow, machine learning"*
3. Click **Analyze Resume**
4. Point out: **Category**, **Confidence %**, **Text preview**
5. Say: *"Text is cleaned → TF-IDF vectorized → Naive Bayes classifies → fallback kicks in if confidence is low."*

**To run locally:**
```powershell
cd resume_screening_api
pip install -r requirements.txt
python setup.py    # first time only — trains model
python app.py
```

---

## Improvement Roadmap (If They Ask "What's Next?")

1. Collect more labeled resume data (biggest impact)
2. Replace TF-IDF with BERT / sentence-transformer embeddings
3. Add Named Entity Recognition (NER) for skill extraction
4. Upgrade search to vector DB semantic search (FAISS / Pinecone)
5. Add authentication, logging, and model versioning for production

---

## Closing Line

"This project shows I can take a real business problem, build an end-to-end ML pipeline from preprocessing to deployment, and make practical engineering trade-offs when pure ML alone isn't enough — which is exactly what happens in industry."

---

<br>

# Mock Interview Q&A — Practice Out Loud

> Read the question, pause, answer without looking, then check the suggested answer.

---

### Q1: Tell me about your Resume Screening project.

**Answer:**
"I built a Flask web application that automates resume classification for recruiters. The user uploads a resume or pastes text, and the system extracts content from PDF, Word, or plain text files. After NLP preprocessing, a TF-IDF plus Naive Bayes classifier predicts the job category from 25 options like Data Science, Java Developer, and DevOps. When model confidence is below 20%, a keyword-based fallback improves the result. The app also provides skill insights and job-description matching. I trained on 169 labeled resumes and deployed it with Gunicorn for production serving."

---

### Q2: Why did you choose Naive Bayes instead of deep learning?

**Answer:**
"Our dataset has only about 169 resumes across 25 categories. Deep learning models like BERT need thousands of samples per class to generalize well — with our data size, they would overfit. Naive Bayes with TF-IDF is a proven baseline for text classification: it's fast to train, lightweight to deploy, interpretable, and works reasonably well on small datasets. It's the right tool for an MVP, and I'd upgrade to BERT once we have more data."

---

### Q3: What is TF-IDF and why did you use it?

**Answer:**
"TF-IDF stands for Term Frequency–Inverse Document Frequency. It converts text into numerical features by giving higher weight to words that appear often in a specific document but rarely across all documents — so common words like 'the' get low weight, but distinctive words like 'TensorFlow' or 'Kubernetes' get high weight. I used it with unigrams and bigrams, max 5000 features, and English stop words removed. It's the standard first approach for document classification before moving to embeddings."

---

### Q4: Explain your preprocessing steps.

**Answer:**
"I apply the same cleaning in both training and inference to avoid train-serve skew. Steps: remove URLs and social media handles, strip punctuation, remove non-ASCII characters, and normalize whitespace. This reduces noise so the TF-IDF vectorizer focuses on meaningful skill and experience terms rather than formatting artifacts from PDF extraction."

---

### Q5: Your accuracy is only 35%. Why should we trust your system?

**Answer:**
"That's a fair question. With 169 samples and 25 categories, many classes have only 1–2 test samples, so pure ML accuracy is limited — that's a data problem, not just a model problem. I addressed this with a hybrid approach: when the model's confidence is below 20%, a keyword fallback maps detected skills — like Python, TensorFlow, Docker — to categories. This makes the system practically useful even when the classifier is uncertain. In production, I'd prioritize collecting more labeled data and moving to embedding-based models."

---

### Q6: What is your keyword fallback and when does it trigger?

**Answer:**
"It's a rule-based safety net. I maintain a dictionary mapping skills to categories — for example, 'tensorflow' and 'pandas' map to Data Science, 'docker' and 'kubernetes' map to DevOps. After the ML model predicts, if confidence is below 20%, I scan the resume for these keywords, count matches per category, and pick the best match. This handles cases where the ML model is uncertain, which happens often with short or unusual resumes."

---

### Q7: How do you handle different file formats?

**Answer:**
"I support PDF, DOCX, DOC, and TXT. For PDFs, I try PyPDF2 first because it's lightweight. If it returns empty text — which happens with scanned or complex layouts — I fall back to pdfplumber. Word files are handled with python-docx. Text files try multiple encodings: UTF-8, Latin-1, and CP1252. Uploaded files are validated by extension, size-limited to 16 MB, and deleted after text extraction for security."

---

### Q8: Walk me through what happens when a user clicks 'Analyze Resume'.

**Answer:**
"Frontend sends a POST to `/predict` with either pasted text or an uploaded file. The backend extracts text if it's a file, then runs `clean_resume()` for preprocessing. The cleaned text goes into the saved sklearn pipeline — TF-IDF transform followed by Naive Bayes predict and predict_proba for confidence. If confidence is below 20%, the keyword fallback runs. The response is JSON with category, confidence percentage, and a text preview. The frontend renders the result."

---

### Q9: How does the insights feature work?

**Answer:**
"The `/insights` endpoint analyzes cleaned resume text. If a Cohere API key is configured, it sends the text to Cohere's chat API with a prompt asking for structured JSON: top 3 skills, years of experience, strengths, and red flags. If the API key is missing or the call fails, a local fallback extracts skills from a predefined list and uses regex to find experience years like '5+ years'. This graceful degradation means the feature always works."

---

### Q10: How does the search/matching feature work?

**Answer:**
"The `/search` endpoint takes a job description and finds the best matching resumes from our dataset. I tokenize and clean both the query and stored resumes, remove stop words, then score each resume by keyword overlap with the query. Resumes with higher overlap get higher scores. I return the top K matches with category, score, and a text preview. It's keyword-based today — I'd upgrade to sentence-transformer embeddings and a vector database for true semantic search in the next version."

---

### Q11: How did you structure the project for deployment?

**Answer:**
"I used a production-ready setup: Gunicorn as the WSGI server, a `wsgi.py` entry point, a Procfile for Heroku/Render, and environment variables for secrets and config via python-dotenv. The model loads lazily on the first request to keep cold starts fast on free-tier hosting. There's a `/health` endpoint for monitoring. File upload limits and secure filename handling protect against abuse. I also wrote a deployment check script that validates all required files and model artifacts before going live."

---

### Q12: What challenges did you face and how did you solve them?

**Answer:**
"Three main challenges. First, small dataset with many categories led to low ML accuracy — I solved this with the hybrid keyword fallback. Second, PDF text extraction is unreliable — I added dual parsers with automatic fallback. Third, on Windows, Unicode characters in log messages crashed the app due to cp1252 encoding — I fixed it by configuring stdout to UTF-8 at startup. Each issue taught me that production ML is as much about engineering robustness as model choice."

---

### Q13: How would you improve this project?

**Answer:**
"Five priorities: one, collect 5,000+ labeled resumes for better generalization. Two, replace TF-IDF with BERT or sentence-transformer embeddings for contextual understanding. Three, add NER for automatic skill and entity extraction. Four, upgrade search to vector-based semantic matching with FAISS or Pinecone. Five, add user feedback — let recruiters correct predictions and use that data to retrain — creating a continuous improvement loop."

---

### Q14: What is the difference between your approach and an ATS system?

**Answer:**
"An Applicant Tracking System is a full HR platform — it manages job postings, applications, interview scheduling, and compliance. My project focuses specifically on the intelligence layer: automatically classifying resumes and extracting insights. In a real company, my ML module would integrate as a microservice inside an ATS — receiving resume text via API and returning classification and match scores. Think of it as the AI engine, not the full product."

---

### Q15: What did you learn from this project?

**Answer:**
"Three key learnings. One, in real-world ML, data quality and quantity matter more than model complexity — our 169-sample dataset limited what any algorithm could achieve. Two, hybrid systems — ML plus rules — often outperform pure ML on small data, and that's an acceptable engineering trade-off. Three, building end-to-end — from file parsing to API to UI to deployment — taught me that ML projects are 20% modeling and 80% engineering, data pipelines, and error handling."

---

## Rapid-Fire Facts (Last-Minute Review)

- **Framework:** Flask
- **Classifier:** Multinomial Naive Bayes
- **Features:** TF-IDF, 5000 max, (1,2)-grams
- **Dataset:** 169 resumes, 25 categories
- **Accuracy:** ~35% test (hybrid fallback improves UX)
- **Fallback threshold:** confidence < 20%
- **File support:** PDF, DOCX, DOC, TXT
- **Max upload:** 16 MB
- **Model file:** `resume_classifier.pkl`
- **Deploy:** Gunicorn + WSGI
- **Optional AI:** Cohere API for insights

---

*Good luck. You built a real, working project — explain it clearly and honestly.*
