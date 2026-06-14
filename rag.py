import os
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def load_multiple_pdfs(pdf_paths):

    all_chunks = []
    metadata = []

    for pdf_path in pdf_paths:

        reader = PdfReader(pdf_path)

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text

        chunks = [
            text[i:i+500]
            for i in range(0, len(text), 500)
        ]

        for chunk in chunks:

            all_chunks.append(chunk)

            metadata.append({
                "source": os.path.basename(pdf_path)
            })

    return all_chunks, metadata


def create_vector_store(chunks):

    embeddings = embedding_model.encode(chunks)

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


def retrieve(question, index, chunks, metadata, k=5):

    question_embedding = embedding_model.encode(
        [question]
    )

    question_embedding = np.array(
        question_embedding,
        dtype="float32"
    )

    distances, indices = index.search(
        question_embedding,
        k
    )

    retrieved_chunks = []
    sources = []

    for idx in indices[0]:

        retrieved_chunks.append(
            chunks[idx]
        )

        sources.append(
            metadata[idx]["source"]
        )

    return retrieved_chunks, list(set(sources))


def ask_question(
        question,
        index,
        chunks,
        metadata
):

    docs, sources = retrieve(
        question,
        index,
        chunks,
        metadata
    )

    context = "\n\n".join(docs)

    prompt = f"""
You are an Enterprise Knowledge Assistant.

Answer only from the context.

If answer is not found say:
'Answer not found in knowledge base.'

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    return answer, sources