# 📄 Document Analysis LLM

A powerful, intelligent document analysis platform that leverages advanced Natural Language Processing (NLP) and Large Language Models (LLMs) to extract meaningful insights from PDF and text documents. Built with Flask and powered by state-of-the-art machine learning models.

---

## ✨ Features

### 🔍 Core Analysis Capabilities

- **Intelligent Summarization**: AI-powered document summaries with key points and insights using Groq's LLM
- **Keyword Extraction**: Automatic identification of important terms and concepts using TF-IDF vectorization
- **Named Entity Recognition**: Extract people, organizations, locations, and dates from your documents
- **Topic Modeling**: Discover underlying themes and topics using Latent Dirichlet Allocation (LDA)
- **Sentiment Analysis**: Understand emotional tone across document sections
- **Important Sentence Extraction**: Identify and rank the most significant sentences

### 📊 Document Metrics

- Word, sentence, and paragraph count
- Estimated reading time calculation
- Document statistics and overview

### 🤖 Intelligent Q&A

- **Semantic Search**: Ask questions about your documents
- **Context-Aware Answers**: Leverages embeddings to find relevant document sections
- **Grounded Responses**: Answers are based only on document content via RAG (Retrieval-Augmented Generation)

### 📁 File Support

- **PDF documents**: Full text extraction with multi-page support
- **Text files**: Plain text document analysis
- **Auto-detection**: Analyzes both file types seamlessly

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Groq API key (get one at [console.groq.com](https://console.groq.com))

### Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd document-analysis-llm
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   - **Windows:**
     ```bash
     .venv\Scripts\activate
     ```
   - **macOS/Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Download spaCy language model**
   ```bash
   python -m spacy download en_core_web_sm
   ```

6. **Configure API credentials**
   Create a `.env` file in the project root directory:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

7. **Run the application**
   ```bash
   python app.py
   ```

8. **Open your browser**
   Navigate to `http://localhost:5000`

---

## 💻 Usage

1. **Upload a Document**: Click the upload area or select a PDF/TXT file
2. **Optional: Ask a Question**: Enter any question about the document
3. **View Analysis**: The system provides:
   - Document summary with key points
   - Top keywords and themes
   - Recognized entities
   - Sentiment analysis
   - Important sentences
   - Q&A responses (if question provided)

---

## 🏗️ Architecture

### Backend Stack
- **Flask**: Lightweight web framework
- **PyPDF2**: PDF text extraction
- **Groq LLM**: AI-powered content analysis (Llama 3.3 70B model)

### NLP & Machine Learning
- **spaCy**: Named entity recognition and linguistic analysis
- **scikit-learn**: TF-IDF, topic modeling (LDA), similarity computations
- **Transformers**: Sentiment analysis (DistilBERT)
- **Sentence Transformers**: Dense vector embeddings for semantic search

### Frontend
- **HTML/CSS**: Clean, responsive user interface
- **Bootstrap integration**: Professional styling

---

## 📋 Dependencies

| Package | Purpose |
|---------|---------|
| `Flask` | Web framework |
| `PyPDF2` | PDF extraction |
| `openai` | LLM client (Groq compatible) |
| `python-dotenv` | Environment configuration |
| `spacy` | NLP toolkit |
| `scikit-learn` | ML algorithms |
| `transformers` | Pre-trained models |
| `sentence-transformers` | Text embeddings |
| `torch` | Deep learning backend |

---

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GROQ_API_KEY` | Your Groq API key | ✅ Yes |

### Customization Options

Edit `app.py` to configure:
- Chunk size for embeddings (default: 250 words)
- Number of top keywords (default: 10)
- Number of topics (default: 4-5)
- LLM model selection
- Temperature and token limits for LLM responses

---

## 📁 Project Structure

```
document-analysis-llm/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── .env                  # Environment variables (create this)
├── templates/
│   └── index.html        # Web interface
├── static/
│   └── style.css         # Styling
└── uploads/              # Temporary file uploads
```

---

## 🎯 Use Cases

- 📚 **Legal/Compliance**: Analyze contracts and regulatory documents
- 📰 **News Analysis**: Extract key points from articles
- 🔬 **Research**: Summarize academic papers and technical documents
- 💼 **Business**: Analyze reports and business documents
- 📖 **Content Curation**: Automatically categorize and summarize content
- 🎓 **Education**: Assist students in document comprehension

---

## ⚙️ Advanced Features

### Semantic Search
- Documents are split into overlapping chunks
- Embeddings capture semantic meaning
- Questions matched against relevant sections using cosine similarity

### Topic Modeling
- Automatically discovers document themes
- Uses Latent Dirichlet Allocation (LDA)
- Useful for understanding document structure and focus

### Sentiment Analysis
- Per-sentence sentiment scoring
- Aggregate sentiment computation
- Identifies overall document tone (positive/negative/neutral)

---

## 🐛 Troubleshooting

### "GROQ_API_KEY not found"
- Ensure `.env` file exists in the project root
- Verify your API key is correctly set
- Restart the application after updating `.env`

### "spaCy model not found"
- Run: `python -m spacy download en_core_web_sm`
- Or the app will attempt automatic download on startup

### Slow performance
- Large documents (>100k words) may take longer to process
- Consider splitting very large documents
- Reduce number of topics or keywords in `app.py`

### PDF extraction issues
- Ensure PDF is text-based (not scanned image)
- Try converting image-based PDFs to text-based PDFs first

---

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:
- Support for additional file formats (DOCX, PPT)
- Multi-language support
- Custom model fine-tuning
- UI improvements

---

## 📄 License

This project is provided as-is for educational and commercial use.

---

## 🔗 Resources

- [Groq API Documentation](https://console.groq.com/docs)
- [spaCy Documentation](https://spacy.io)
- [scikit-learn Documentation](https://scikit-learn.org)
- [Sentence Transformers](https://www.sbert.net)

---

## ⭐ Key Highlights

✅ **Production-Ready**: Error handling and validation throughout  
✅ **Scalable**: Efficient text processing and embedding techniques  
✅ **Intelligent**: Combines multiple NLP approaches for comprehensive analysis  
✅ **User-Friendly**: Simple, intuitive web interface  
✅ **Extensible**: Easy to add new analysis features  

---

**Built with ❤️ for document intelligence**
