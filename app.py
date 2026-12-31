import os
import streamlit as st

from dotenv import load_dotenv

from services.pdf_processor import extract_pdf_documents
from services.embedding_service import create_vector_database
from services.rag_service import generate_answer


# Load environment variables from .env
load_dotenv()


# Configure Streamlit page
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="centered"
)


# Application heading
st.title("📄 PDF RAG Assistant")

st.write(
    "Upload a PDF document and ask questions "
    "based on its content."
)


# Check OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "OpenAI API key not found. "
        "Please add it to your .env file."
    )
    st.stop()


# Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "last_answer" not in st.session_state:
    st.session_state.last_answer = None


# PDF upload section
st.subheader("Upload your PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)


# Process PDF button
if uploaded_file is not None:

    if st.button("Process PDF"):

        try:

            with st.spinner("Processing your PDF..."):

                # Extract PDF text
                documents = extract_pdf_documents(
                    uploaded_file
                )

                # Create embeddings and FAISS database
                vectorstore, chunks = create_vector_database(
                    documents
                )

                # Save the vector database in session state
                st.session_state.vectorstore = vectorstore

                st.session_state.pdf_name = uploaded_file.name

                st.session_state.last_answer = None

                st.success("PDF processed successfully!")

                st.write(
                    f"Pages extracted: {len(documents)}"
                )

                st.write(
                    f"Chunks created: {len(chunks)}"
                )

        except Exception as e:

            st.error(f"Error processing PDF: {e}")


# Question-answering section
if st.session_state.vectorstore is not None:

    st.divider()

    st.success(
        f"Active PDF: {st.session_state.pdf_name}"
    )

    st.subheader("Ask your question")

    question = st.text_input(
        "Enter your question:"
    )

    if st.button("Get Answer"):

        if question.strip():

            try:

                with st.spinner("Searching for an answer..."):

                    answer, pages = generate_answer(
                        st.session_state.vectorstore,
                        question
                    )

                    st.session_state.last_answer = {
                        "answer": answer,
                        "pages": pages
                    }

            except Exception as e:

                st.error(f"Error generating answer: {e}")

        else:

            st.warning("Please enter a question.")


    # Display generated answer
    if st.session_state.last_answer:

        st.divider()

        st.subheader("Generated Answer")

        st.write(
            st.session_state.last_answer["answer"]
        )

        st.subheader("Source PDF Pages")

        pages = st.session_state.last_answer["pages"]

        if pages:

            page_text = ", ".join(
                str(page) for page in pages
            )

            st.info(
                f"Relevant retrieved pages: {page_text}"
            )

        else:

            st.write("No source pages found.")