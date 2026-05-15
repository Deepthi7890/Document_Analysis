import os
import re
import math
import numpy as np
from flask import Flask, request, render_template
import PyPDF2
from openai import OpenAI
from dotenv import load_dotenv

# NLP stack
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
import spacy
from sentence_transformers import SentenceTransformer

def simple_sent_tokenize(text):
    if not text or not text.strip():
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]

def simple_word_tokenize(text):
    return re.findall(r"\b\w+\b", text)

app = Flask(__name__)

# Load environment variables (look for .env at the repo root)
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
dotenv_path = os.path.join(root_dir, ".env")
load_dotenv(dotenv_path, override=True)

groq_api_key = os.getenv("GROQ_API_KEY")
api_key = (groq_api_key or os.getenv("groq_api_key") or "").strip()

if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY (or groq_api_key) is not set in the .env file or environment. "
        "Make sure your .env contains a line like: GROQ_API_KEY=your_key_here"
    )

if api_key.upper().startswith("YOUR_"):
    raise RuntimeError(
        "GROQ_API_KEY appears to be the placeholder value. "
        "Replace GROQ_API_KEY in your .env with a real Groq API key."
    )

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf", "txt"}

# Load spaCy model once
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    # Attempt automatic download if the model is missing
    import subprocess
    import sys

    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load("en_core_web_sm")
    except Exception as e:
        raise RuntimeError(
            "spaCy model en_core_web_sm is not installed and automatic download failed. "
            "Run: python -m spacy download en_core_web_sm"
            f" (details: {e})"
        )

# Embeddings model (sentence-transformers)
try:
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    raise RuntimeError(f"Error loading sentence-transformers model: {e}")

# Sentiment analysis pipeline
sentiment_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_pdf(path):
    text = ""
    try:
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                ptext = page.extract_text() or ""
                text += ptext + "\n"
    except Exception:
        return ""
    return text.strip()


def extract_text_from_txt(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def extract_text(path):
    ext = path.rsplit('.', 1)[-1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(path)
    if ext == 'txt':
        return extract_text_from_txt(path)
    return ""


def compute_statistics(text):
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences = simple_sent_tokenize(text)
    words = simple_word_tokenize(text)
    word_count = len(words)
    sentence_count = len(sentences)
    paragraph_count = len(paragraphs)
    reading_time_min = round(word_count / 200.0, 2)
    return {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'paragraph_count': paragraph_count,
        'reading_time_minutes': reading_time_min,
    }


def generate_summary(document_text):
    prompt = f"""
Analyze the following document and return a structured response.

Summary:
- Brief concise summary

Key Points:
- Itemized bullet points

Important Insights:
- Itemized deeper insights

Document:
{document_text}
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a document analysis assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )

        raw = response.choices[0].message.content
    except Exception:
        raw = ""

    if not raw:
        sent = simple_sent_tokenize(document_text)
        summary = " ".join(sent[:3]) if len(sent) > 0 else ""
        key_points = "\n".join([f"- {s.strip()}" for s in sent[:5]])
        insights = "- Document length: {} words".format(len(simple_word_tokenize(document_text)))
        return summary, key_points, insights

    summary = ""
    key_points = ""
    insights = ""
    current = None

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith('summary:'):
            current = 'summary'
            summary = line[len('summary:'):].strip()
            continue
        if lower.startswith('key points:'):
            current = 'key_points'
            key_points = line[len('key points:'):].strip()
            continue
        if lower.startswith('important insights:'):
            current = 'insights'
            insights = line[len('important insights:'):].strip()
            continue
        if current == 'summary':
            summary += ' ' + line
        elif current == 'key_points':
            key_points += '\n' + line
        elif current == 'insights':
            insights += '\n' + line

    return summary.strip(), key_points.strip(), insights.strip()


def extract_keywords(text, top_n=10):
    try:
        vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2), max_df=0.85)
        tfidf = vectorizer.fit_transform([text])
        features = np.array(vectorizer.get_feature_names_out())
        scores = np.asarray(tfidf.sum(axis=0)).ravel()
        top_indices = scores.argsort()[::-1][:top_n]
        return [features[i] for i in top_indices if scores[i] > 0]
    except Exception:
        return []


def detect_entities(text):
    doc = nlp(text)
    entities = {'people': set(), 'organizations': set(), 'locations': set(), 'dates': set()}
    for ent in doc.ents:
        if ent.label_ == 'PERSON':
            entities['people'].add(ent.text)
        elif ent.label_ in ('ORG',):
            entities['organizations'].add(ent.text)
        elif ent.label_ in ('GPE', 'LOC'):
            entities['locations'].add(ent.text)
        elif ent.label_ == 'DATE':
            entities['dates'].add(ent.text)
    return {k: sorted(v) for k, v in entities.items()}


def extract_topics(text, n_topics=4):
    try:
        vectorizer = CountVectorizer(stop_words='english', max_df=0.9, min_df=2)
        dtm = vectorizer.fit_transform([text])
        if dtm.shape[1] < 5 or dtm.shape[0] < 1:
            return []
        lda = LatentDirichletAllocation(n_components=min(n_topics, 4), random_state=42)
        lda.fit(dtm)
        words = vectorizer.get_feature_names_out()
        topics = []
        for comp in lda.components_:
            terms = [words[idx] for idx in comp.argsort()[-5:][::-1]]
            topics.append(' '.join(terms))
        return topics
    except Exception:
        return []


def extract_important_sentences(text, top_k=5):
    sentences = simple_sent_tokenize(text)
    if len(sentences) <= 1:
        return sentences
    try:
        vectorizer = TfidfVectorizer(stop_words='english')
        vecs = vectorizer.fit_transform(sentences)
        sim = cosine_similarity(vecs)
        scores = sim.sum(axis=1)
        ranked_indices = np.argsort(scores)[::-1]
        unique_sentences = []
        for idx in ranked_indices:
            sent = sentences[idx].strip()
            if sent and sent not in unique_sentences:
                unique_sentences.append(sent)
            if len(unique_sentences) >= top_k:
                break
        return unique_sentences
    except Exception:
        unique_sentences = []
        for s in sentences:
            s = s.strip()
            if s and s not in unique_sentences:
                unique_sentences.append(s)
            if len(unique_sentences) >= top_k:
                break
        return unique_sentences


def text_to_chunks(text, chunk_size=250, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks


def build_embeddings(chunks):
    try:
        embeddings = embed_model.encode(chunks, convert_to_numpy=True)
        return embeddings
    except Exception:
        return np.zeros((len(chunks), 384))


def answer_question(question, chunks, chunk_embeddings):
    if not question or not chunks:
        return ""
    try:
        q_vec = embed_model.encode([question], convert_to_numpy=True)
        sims = cosine_similarity(q_vec, chunk_embeddings)[0]
        best_idx = np.argsort(sims)[::-1][:3]
        context = "\n\n".join(chunks[idx] for idx in best_idx)
        prompt = f"Use only the following document text to answer the question.\n\nContext:\n{context}\n\nQ: {question}\nA:"
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a helpful assistant answering based only on document context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=300
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return "Could not answer the question at this time."


def analyze_sentiment(text):
    sentences = simple_sent_tokenize(text)
    if not sentences:
        return {'positive': 0, 'neutral': 0, 'negative': 0, 'label': 'neutral'}

    pos, neu, neg = 0.0, 0.0, 0.0
    for s in sentences:
        result = sentiment_model(s)[0]
        label = result['label'].lower()
        score = float(result['score'])
        if label == 'positive':
            pos += score
        elif label == 'negative':
            neg += score
        else:
            neu += score

    total = pos + neg + neu
    if total <= 0:
        return {'positive': 0, 'neutral': 0, 'negative': 0, 'label': 'neutral'}

    positive = round((pos / total) * 100, 2)
    negative = round((neg / total) * 100, 2)
    neutral = round((neu / total) * 100, 2)
    overall = 'positive' if positive > max(negative, neutral) else 'negative' if negative > max(positive, neutral) else 'neutral'
    return {'positive': positive, 'neutral': neutral, 'negative': negative, 'label': overall}


@app.route('/', methods=['GET', 'POST'])
def index():
    analysis = None
    error = None

    if request.method == 'POST':
        file = request.files.get('file')
        question = request.form.get('question', '').strip()

        if not file or file.filename == '':
            error = 'No file selected. Please upload a PDF or TXT file.'
            return render_template('index.html', error=error)

        if not allowed_file(file.filename):
            error = 'Invalid file type. Upload PDF or TXT.'
            return render_template('index.html', error=error)

        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        file_size_kb = round(os.path.getsize(filepath) / 1024.0, 2)
        file_type = filename.rsplit('.', 1)[-1].lower()
        processing_status = 'Uploaded'

        text = extract_text(filepath)
        processing_status = 'Analyzing'

        if not text.strip():
            os.remove(filepath)
            error = 'Document text is empty or failed to parse.'
            return render_template('index.html', error=error)

        statistics = compute_statistics(text)
        summary, key_points, insights = generate_summary(text)
        keywords = extract_keywords(text, top_n=10)
        # Named entity extraction removed, per request
        entities = {'people': [], 'organizations': [], 'locations': [], 'dates': []}
        topics = extract_topics(text, n_topics=5)
        important_sentences = extract_important_sentences(text, top_k=6)

        chunks = text_to_chunks(text, chunk_size=250, overlap=50)
        chunk_embeddings = build_embeddings(chunks)
        qa_answer = answer_question(question, chunks, chunk_embeddings) if question else ''

        processing_status = 'Completed'

        analysis = {
            'filename': filename,
            'file_type': file_type,
            'file_size_kb': file_size_kb,
            'processing_status': processing_status,
            'summary': summary,
            'key_points': key_points,
            'insights': insights,
            'statistics': statistics,
            'keywords': keywords,
            'entities': entities,
            'topics': topics,
            'important_sentences': important_sentences,
            'sentiment': analyze_sentiment(text),
            'question': question,
            'qa_answer': qa_answer,
        }

        try:
            os.remove(filepath)
        except Exception:
            pass

    return render_template('index.html', analysis=analysis, error=error)


if __name__ == '__main__':
    app.run(debug=True)
