# Document Q&A Assistant Using RAG

## Project Overview

The Document Q&A Assistant is an AI-powered application developed using Retrieval-Augmented Generation (RAG). It allows users to upload multiple PDF documents and ask questions based on their content.

The application retrieves relevant information from uploaded documents and generates answers using a locally running Large Language Model (LLM).

## Features

- Upload multiple PDF documents.
- Extract text from PDF files.
- Split extracted text into smaller chunks.
- Generate text embeddings.
- Store and search embeddings using FAISS.
- Retrieve relevant document content.
- Generate answers using a local Ollama language model.
- Display source document information.
- Interactive chat interface using Streamlit.

## Technologies Used

- Python
- Streamlit
- PyPDF
- FastEmbed
- all-MiniLM-L6-v2
- FAISS
- Ollama
- Qwen2.5:0.5b
- NumPy

## Project Structure

```text
RAG_Document_Assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── documents/
│
├── src/
│   ├── __init__.py
│   ├── pdf_reader.py
│   ├── text_chunker.py
│   ├── embedding_generator.py
│   ├── vector_database.py
│   ├── retriever.py
│   └── llm.py
│
└── tests/
    ├── test_pdf_reader.py
    ├── test_text_chunker.py
    ├── test_embeddings.py
    ├── test_vector_database.py
    ├── test_retriever.py
    └── test_rag.py
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG_Document_Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install and start Ollama

Install Ollama and download the required model:

```bash
ollama pull qwen2.5:0.5b
```

Ensure the Ollama service is running.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

## Testing and Evaluation

The RAG application was tested using 15 questions based on the uploaded PDF documents.

| Metric | Result |
|---|---:|
| Total Questions | 15 |
| Correct Answers | 15 |
| Incorrect Answers | 0 |
| Test Accuracy | 100% |

The reported accuracy applies to the selected test questions and documents.

## Conclusion

The project demonstrates a working Retrieval-Augmented Generation pipeline for PDF-based question answering. It combines document extraction, text chunking, embeddings, vector similarity search, and local language-model answer generation.

The application helps users retrieve information from multiple PDF documents through a simple chat interface.