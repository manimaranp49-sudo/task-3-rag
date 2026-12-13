AI Document Question Answering System

Project Description

This project answers questions based on uploaded PDF documents using Retrieval Augmented Generation (RAG).

Features

- Upload PDF documents.
- Split documents into smaller chunks.
- Generate embeddings using Sentence Transformers.
- Retrieve relevant passages based on user questions.
- Generate answers using Gemini AI.
- Display retrieved passages as sources.
- Respond with "Not found in documents" when information is unavailable.

Technologies Used

- Python
- Streamlit
- Google Gemini API
- Sentence Transformers
- PyPDF
- NumPy

Installation

Install the required libraries:

pip install -r requirements.txt

Run the Project

streamlit run app.py

API Key Setup

Create a ".env" file and add your Gemini API key:

GEMINI_API_KEY=your_api_key

Conclusion

This project demonstrates document-based question answering using RAG with retrieved source passages.