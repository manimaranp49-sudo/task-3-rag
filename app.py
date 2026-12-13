import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
model = SentenceTransformer("all-MiniLM-L6-v2")

st.title("AI Document Question Answering System")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = ""

    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        text += f"\n[Page {page_num + 1}]\n{page_text}"

    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    embeddings = model.encode(chunks)

    question = st.text_input("Ask a question about your document")

    if st.button("Get Answer") and question:
        q_embedding = model.encode([question])
        scores = np.dot(embeddings, q_embedding[0])

        best_indices = np.argsort(scores)[-3:][::-1]
        passages = [chunks[i] for i in best_indices if scores[i] > 0.25]

        if not passages:
            st.warning("Not found in documents.")
        else:
            context = "\n".join(passages)

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=f"""
                Answer only using the document passages below.
                If the answer is not present, say:
                Not found in documents.

                Passages:
                {context}

                Question: {question}
                """
            )

            st.subheader("Answer")
            st.write(response.text)

            st.subheader("Retrieved Passages")
            for passage in passages:
                st.write(passage)