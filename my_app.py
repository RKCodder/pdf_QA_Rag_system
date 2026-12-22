from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import streamlit as st
import dotenv
import tempfile
import os

# Load env
dotenv.load_dotenv()

st.title("PDF question answer system")

# Check API Key
groq_api = os.getenv("GROQ_API_KEY")


# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF File",
    type="pdf"
)

if uploaded_file:

    try:

        # Save PDF temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_pdf_path = tmp_file.name

        st.success("PDF Uploaded Successfully")

        # Load PDF
        loader = PyPDFLoader(temp_pdf_path)
        docs = loader.load()

        st.write("Pages Loaded:", len(docs))

        # Split Text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        split_doc = text_splitter.split_documents(docs)

        st.write("Chunks Created:", len(split_doc))

        # Embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )

        # Vector Store
        vectorstore = FAISS.from_documents(
            split_doc,
            embeddings
        )

        retriever = vectorstore.as_retriever()

        # LLM
        llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0
        )

        query = st.text_input("Ask a question about the PDF content:")

        # Retrieve relevant docs
        retrieved_docs = retriever.invoke(query)

        st.write("Retrieved Docs:", len(retrieved_docs))

        # Context
        context = "\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )

        # Final Prompt
        final_prompt = f"""
        You are a pdf question answering assistant.

        {context}

        Answer the following questions based on the provided content:

         1. question asked by users
         2. If the answer is not available in the context,say: "Sorry, this information is not available in the uploaded PDF.
         3. be concise and to the point

        User Question:
        {query}

        Answer:
        """

        st.info("Generating Response...")

        # Generate Response
        response = llm.invoke(final_prompt)

        # Output
        st.subheader("pdf question answers results")

        st.write(response.content)

    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.info("Please upload a PDF")