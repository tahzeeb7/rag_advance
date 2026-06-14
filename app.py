import os
import streamlit as st

from rag import (
    load_multiple_pdfs,
    create_vector_store,
    ask_question
)

st.set_page_config(
    page_title="Enterprise Knowledge Base AI",
    layout="wide"
)

st.title(
    "🧠 Enterprise Knowledge Base AI"
)

st.markdown(
    "Upload multiple documents and chat with your organization's knowledge."
)

uploaded_files = st.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    os.makedirs(
        "uploads",
        exist_ok=True
    )

    pdf_paths = []

    for file in uploaded_files:

        path = os.path.join(
            "uploads",
            file.name
        )

        with open(path, "wb") as f:
            f.write(file.read())

        pdf_paths.append(path)

    with st.spinner(
        "Building Knowledge Base..."
    ):

        chunks, metadata = load_multiple_pdfs(
            pdf_paths
        )

        index = create_vector_store(
            chunks
        )

    st.success(
        "Knowledge Base Ready"
    )

    question = st.chat_input(
        "Ask anything..."
    )

    if question:

        answer, sources = ask_question(
            question,
            index,
            chunks,
            metadata
        )

        st.chat_message(
            "user"
        ).write(question)

        st.chat_message(
            "assistant"
        ).write(answer)

        st.subheader(
            "Sources"
        )

        for source in sources:

            st.write(
                f"📄 {source}"
            )