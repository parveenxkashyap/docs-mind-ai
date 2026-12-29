# DocMind

Grounded Q&A over PDF, Markdown, and text documents using LangChain, FAISS, and Google Gemini (`gemini-embedding-001`).

[![CI](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-v3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-v1.32+-red.svg)
![LangChain](https://img.shields.io/badge/langchain-latest-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Last Commit](https://img.shields.io/github/last-commit/parveenxkashyap/docs-mind-ai)
[![Live Demo](https://img.shields.io/badge/demo-online-green.svg)](https://docs-mind-ai.streamlit.app/)

## 🎯 Overview

- **Multi-document indexing**: Upload one or more `.pdf`, `.txt`, or `.md` files into a unified FAISS vector store using `models/gemini-embedding-001`.
- **History-aware retrieval**: Enriches follow-up questions with recent conversation context and streams grounded answers.
- **Grounded source citations**: Expandable source drawers under each answer show exact filenames, page numbers, and text excerpts.
- **Current Gemini models**: Supports `gemini-3-flash-preview`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`, and `gemini-2.5-pro`.
- **Markdown export**: Download the conversation history as a `.md` file.

## 🌐 Live Demo

Try it out here: [DocsMind AI Live Demo](https://docs-mind-ai.streamlit.app/)

## ✨ Features

- 📁 **Multi-format Support**: Process PDF and text files seamlessly
- 🤖 **Multiple AI Models**: Support for various Google Gemini models (2.5 Pro, Flash, 2.0 Flash, etc.)
- 💬 **Interactive Chat**: Natural language conversation with document content
- 🔍 **Smart Search**: Vector-based similarity search using FAISS
- 📊 **Session Management**: Chat history, export functionality, and session persistence
- 🎨 **Modern UI**: Clean, responsive Streamlit interface with real-time updates
- 📈 **Progress Tracking**: Visual feedback during document processing
- 🔄 **Streaming Responses**: Real-time AI response streaming with typing indicators
- 🛡️ **Fallback System**: Automatic HuggingFace embeddings if Google quota exceeded

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **AI/ML**: Google Gemini API, LangChain
- **Vector Store**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Google Generative AI Embeddings
- **Document Processing**: PyPDFLoader, TextLoader
- **Environment**: Python 3.11+, Docker support

## 📋 Prerequisites

- Python 3.11 or higher
- Google Gemini API Key ([Get one here](https://makersuite.google.com/app/apikey))
- Internet connection for API access

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/parveenxkashyap/docs-mind-ai.git
cd docs-mind-ai
```

### 2. Install Dependencies

```bash
uv sync
```

### 3. Set Up Environment

```bash
uv venv
# Edit .env and add your Google API key
```

### 4. Run the Application

```bash
streamlit run app.py
```

### 5. Access the App

Open your browser and navigate to `http://localhost:8501`

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

Alternatively, you can enter your API key directly in the app's sidebar.

### Supported Models

- `gemini-2.5-pro` (Most capable, recommended for complex analysis)
- `gemini-2.5-flash` (Balanced performance and speed)
- `gemini-2.5-flash-lite` (Lightweight and fast)
- `gemini-2.0-flash` (Fast responses, good accuracy)
- `gemini-1.5-pro` (Reliable baseline)
- `gemini-1.5-flash` (Quick processing)

### Configurable Parameters

```python
CHUNK_SIZE = 1000          # Text chunk size for processing
CHUNK_OVERLAP = 100        # Overlap between chunks for context
RETRIEVER_K = 4           # Number of similar chunks to retrieve
EMBEDDING_MODEL = "models/gemini-embedding-exp-03-07"
```

## 📱 How to Use

1. **Enter API Key**: Add your Google Gemini API key in the sidebar
2. **Upload Document**: Click "📁 Upload your document" and select a PDF or TXT file
3. **Process Document**: Click "🚀 Process Document" to extract and index the content
4. **Start Chatting**: Ask questions about the document content in natural language
5. **Export Chat**: Download your conversation history anytime using the sidebar

### Supported File Formats

- **PDF**: `.pdf` files (text-based, not scanned images)
- **Text**: `.txt` files (plain text documents)
- **Size Limit**: Up to 100MB (recommended: <10MB for optimal performance)

### Example Queries

- "What is the main topic of this document?"
- "Summarize the key findings in chapter 3"
- "What does the author say about machine learning?"
- "List all the recommendations mentioned"
- "Explain the methodology used in this research"

## ⚠️ Current Limitations

- **File Types**: Currently supports only PDF and TXT formats
- **Language**: Optimized for English documents
- **Processing Time**: Large documents (>50 pages) may take longer to process
- **API Limits**: Subject to Google Gemini API rate limits and quotas
- **Scanned PDFs**: Does not support OCR for image-based PDFs

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  File Upload    │───▶│  Text Splitter   │───▶│   Embeddings    │
│  (PDF/TXT)      │    │  (Chunking)      │    │  (Google AI)    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                        │
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Streamlit UI   │◀───│   Chat Chain     │◀───│   FAISS Store   │
│   (Frontend)    │    │  (LangChain)     │    │ (Vector Search) │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                               │
                       ┌──────────────────┐
                       │  Gemini Models   │
                       │ (Generation AI)  │
                       └──────────────────┘
```

## 📁 Project Structure

```
document-rag-assistant/
│
├── app.py              # Main Streamlit application
│
├── notebooks/
│   └── rag_notebook.ipynb    # Beginner-level RAG notebook demo
│
├── data/                   # Sample documents (PDF/TXT)
|   └── FastAPI Modern Python Web Development.pdf
│
├── requirements.txt        # Python dependencies
├── .env.example            # Example API key file
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation
```

## 📊 Performance Metrics

- **Processing Speed**: ~2-5 seconds for typical documents (10-50 pages)
- **Memory Usage**: Optimized vector storage with FAISS
- **Accuracy**: High precision with 4-chunk retrieval system
- **Container Size**: ~380MB (optimized Docker image)
- **Response Time**: Sub-second for most queries

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Setup

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 Future Roadmap

- [ ] Support for more document formats (DOCX, HTML, Markdown)
- [ ] Multi-document conversation capabilities
- [ ] OCR support for scanned PDFs
- [ ] Advanced filtering and search options
- [ ] Integration with cloud storage services (Google Drive, Dropbox)
- [ ] API endpoint for programmatic access
- [ ] Batch processing for multiple documents
- [ ] Custom embedding model options
- [ ] Multi-language document support
- [ ] Document summarization features

## 🐛 Known Issues

- Large PDF files (>100MB) may cause memory issues
- Some complex PDF layouts may not parse correctly
- API rate limiting may affect performance during peak usage
- Embedded images in PDFs are not processed

## 🔧 Troubleshooting

### Common Issues

**"API key not found" error:**
- Ensure your Google Gemini API key is correctly set
- Check that the key has proper permissions

**Document processing fails:**
- Verify the document format is supported (PDF/TXT)
- Ensure the file is not corrupted or password-protected

**Slow processing:**
- Try using a smaller document or different model
- Check your internet connection

**Out of memory:**
- Reduce document size or restart the application
- For Docker: increase memory limits

## 📄 License

This project is licensed under the MIT License

## 🙏 Acknowledgments

- [Streamlit](https://streamlit.io/) for the amazing web framework
- [LangChain](https://langchain.com/) for RAG implementation tools
- [Google AI](https://ai.google.dev/) for Gemini API access
- [FAISS](https://github.com/facebookresearch/faiss) for efficient vector similarity search
- [PyPDFLoader](https://python.langchain.com/docs/modules/data_connection/document_loaders/integrations/pypdf) for PDF processing

---

Built with 🖤 using Streamlit and Google Gemini AI
