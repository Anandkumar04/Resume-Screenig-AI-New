import os
import re
import json
import requests

SKILL_LIST = [
    'python', 'sql', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'nlp', 'spark',
    'keras', 'aws', 'docker', 'git', 'linux', 'hadoop', 'matplotlib', 'seaborn', 'flask'
]


def _local_extract(cleaned_text):
    text = cleaned_text.lower()
    skills = [s for s in SKILL_LIST if s in text]
    years = None
    m = re.search(r"(\d+)\+?\s+years", text)
    if m:
        try:
            years = int(m.group(1))
        except Exception:
            years = None
    strengths = skills[:3]
    red_flags = []
    if 'looking for' in text and 'remote' in text:
        red_flags.append('Open to any role (low focus)')
    return {
        'top_3_skills': strengths,
        'experience_years': years,
        'strengths': strengths,
        'red_flags': red_flags,
    }


def generate_cohere_insight(cleaned_resume_text: str) -> dict:
    """Call Cohere (chat) to get structured JSON insight. Fallback to local extraction when no key or on error.

    Returns a dict with keys: top_3_skills (list), experience_years (int or null), strengths (list), red_flags (list)
    """
    api_key = os.getenv('COHERE_API_KEY')
    if not api_key:
        return _local_extract(cleaned_resume_text)

    # Craft a strict instruction to return JSON only
    prompt = (
        "You are a resume analyst. Analyze the resume text and RETURN ONLY a JSON object with these keys:"
        " top_3_skills (array of strings), experience_years (integer or null), strengths (array of strings),"
        " red_flags (array of strings). Do NOT return any additional explanation. If a value is unknown, use null or empty array."
        f"\n\nResume:\n{cleaned_resume_text[:7000]}"
    )

    try:
        resp = requests.post(
            'https://api.cohere.com/v2/chat',
            headers={
                'Authorization': f'Bearer {api_key}',
                'Content-Type': 'application/json',
            },
            json={
                'model': os.getenv('COHERE_MODEL', 'command-r-plus'),
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0.2,
                'max_tokens': 300,
            },
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()

        # Cohere chat responses may vary; try to extract text output
        message = payload.get('message') or payload.get('messages') or payload.get('output')
        text = None
        if isinstance(message, dict):
            # new-style
            content = message.get('content')
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get('type') == 'text':
                        text = part.get('text')
                        break
        if text is None:
            # older fallback keys
            text = payload.get('text') or payload.get('generation')

        if not text:
            return _local_extract(cleaned_resume_text)

        # Find first JSON object in the returned text
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            # Try parsing entire text as JSON
            try:
                return resp.json()
            except Exception:
                return _local_extract(cleaned_resume_text)

        json_text = m.group(0)
        try:
            parsed = json.loads(json_text)
            # Ensure keys exist
            return {
                'top_3_skills': parsed.get('top_3_skills') or parsed.get('skills') or [],
                'experience_years': parsed.get('experience_years') or parsed.get('years') or None,
                'strengths': parsed.get('strengths') or [],
                'red_flags': parsed.get('red_flags') or parsed.get('concerns') or [],
            }
        except Exception:
            return _local_extract(cleaned_resume_text)

    except Exception:
        return _local_extract(cleaned_resume_text)
*** End Patch