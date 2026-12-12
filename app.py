
import streamlit as st
import tempfile
import os
import gc

from fastembed import TextEmbedding

from src.pdf_reader import read_pdf
from src.text_chunker import split_text
from src.vector_database import create_vector_database
from src.retriever import retrieve_documents_with_sources
from src.llm import generate_answer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():

    return TextEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


model = load_embedding_model()


# ==========================================
# 3. SESSION STATE
# ==========================================

defaults = {
    "chunks": None,
    "index": None,
    "chunk_sources": [],
    "source_file": "",
    "messages": []
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.title("📄 RAG Document Q&A Assistant")

st.write(
    "Upload multiple PDF documents and ask questions "
    "using Retrieval-Augmented Generation (RAG)."
)

st.divider()


# ==========================================
# 5. SIDEBAR - PDF UPLOAD
# ==========================================

st.sidebar.header("📁 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================
# 6. PROCESS DOCUMENTS
# ==========================================

if st.sidebar.button(
    "Process Documents",
    type="primary",
    use_container_width=True
):

    if not uploaded_files:

        st.sidebar.error("Please upload at least one PDF.")

    else:

        all_chunks = []
        all_chunk_sources = []
        all_file_names = []

        progress = st.progress(0)
        status = st.empty()

        try:

            # ------------------------------
            # STEP 1: READ PDF DOCUMENTS
            # ------------------------------

            for file_number, uploaded_file in enumerate(uploaded_files):

                status.info(
                    f"Reading document: {uploaded_file.name}"
                )

                temp_path = None

                try:

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(
                            uploaded_file.getbuffer()
                        )

                        temp_path = temp_file.name

                    text = read_pdf(temp_path)

                finally:

                    if temp_path and os.path.exists(temp_path):
                        os.unlink(temp_path)

                if text.strip():

                    chunks = split_text(text)

                    all_chunks.extend(chunks)

                    all_chunk_sources.extend(
                        [uploaded_file.name] * len(chunks)
                    )

                    all_file_names.append(uploaded_file.name)

                else:

                    st.warning(
                        f"No readable text found in "
                        f"{uploaded_file.name}"
                    )

                progress.progress(
                    int(
                        (file_number + 1)
                        / len(uploaded_files) * 40
                    )
                )

            # ------------------------------
            # STEP 2: VALIDATE DOCUMENTS
            # ------------------------------

            if not all_chunks:

                raise ValueError(
                    "No readable text found in uploaded PDFs. "
                    "Scanned PDFs may require OCR."
                )

            # ------------------------------
            # STEP 3: GENERATE EMBEDDINGS
            # ------------------------------

            status.info(
                f"Generating embeddings for "
                f"{len(all_chunks)} chunks..."
            )

            embeddings = list(
                model.embed(
                    all_chunks,
                    batch_size=8
                )
            )

            progress.progress(75)

            # ------------------------------
            # STEP 4: CREATE FAISS DATABASE
            # ------------------------------

            status.info(
                "Creating FAISS vector database..."
            )

            index = create_vector_database(embeddings)

            progress.progress(100)

            # ------------------------------
            # STEP 5: SAVE SESSION DATA
            # ------------------------------

            st.session_state.chunks = all_chunks

            st.session_state.index = index

            st.session_state.chunk_sources = all_chunk_sources

            st.session_state.source_file = ", ".join(
                all_file_names
            )

            st.session_state.messages = []

            status.success(
                "All documents processed successfully!"
            )

            st.sidebar.success(
                f"{len(all_file_names)} PDF(s) processed!"
            )

            gc.collect()

        except Exception as e:

            status.error(
                f"Document processing failed: {str(e)}"
            )

            st.sidebar.error("Processing failed. Check the error.")


# ==========================================
# 7. DOCUMENT STATUS
# ==========================================

if st.session_state.index is not None:

    st.success("✅ Documents are ready for questions!")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Chunks",
            len(st.session_state.chunks)
        )

    with col2:

        st.metric(
            "Uploaded PDFs",
            len(st.session_state.source_file.split(", "))
        )

    with st.expander("View uploaded document names"):

        for filename in st.session_state.source_file.split(", "):

            st.write(f"📄 {filename}")

else:

    st.info(
        "Upload and process PDF documents to begin."
    )


st.divider()


# ==========================================
# 8. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            st.markdown("**Source documents:**")

            for source in message["sources"]:

                st.write(f"📄 {source}")

            with st.expander("View retrieved document content"):

                for item in message["context"]:

                    st.write(f"Source: {item['source']}")

                    st.write(item["text"])

                    st.divider()


# ==========================================
# 9. CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask a question about your documents..."
)


# ==========================================
# 10. GENERATE ANSWER
# ==========================================

if question:

    if st.session_state.index is None:

        st.warning(
            "Please upload and process PDF documents first."
        )

    else:

        # Display user question

        st.session_state.messages.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    # --------------------------
                    # RETRIEVE DOCUMENTS
                    # --------------------------

                    results = retrieve_documents_with_sources(
                        question,
                        model,
                        st.session_state.index,
                        st.session_state.chunks,
                        st.session_state.chunk_sources
                    )

                    if not results:

                        answer = (
                            "The information is not available "
                            "in the uploaded documents."
                        )

                        sources = []

                    else:

                        # --------------------------
                        # PREPARE CONTEXT
                        # --------------------------

                        context = "\n".join(
                            item["text"] for item in results
                        )

                        # --------------------------
                        # GENERATE AI ANSWER
                        # --------------------------

                        answer = generate_answer(
                            question,
                            context
                        )

                        sources = list(dict.fromkeys(
                            item["source"] for item in results
                        ))

                # --------------------------
                # DISPLAY ANSWER
                # --------------------------

                st.write(answer)

                st.markdown("**Source documents:**")

                for source in sources:

                    st.write(f"📄 {source}")

                # --------------------------
                # DISPLAY RETRIEVED CONTEXT
                # --------------------------

                with st.expander(
                    "View retrieved document content"
                ):

                    for item in results:

                        st.write(
                            f"Source: {item['source']}"
                        )

                        st.write(item["text"])

                        st.divider()

                # --------------------------
                # SAVE CHAT HISTORY
                # --------------------------

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": sources,

                    "context": results

                })

            except Exception as e:

                st.error(
                    f"Unable to generate answer: {str(e)}"
                )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "RAG Document Q&A Assistant | "
    "Powered by FastEmbed, FAISS, Ollama and Streamlit"
)
