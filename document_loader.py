from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tempfile
import os
import streamlit as st

def load_and_split_documents(uploaded_files):
    """
    Load and split uploaded PDF files into document chunks.
    
    Args:
        uploaded_files: List of uploaded file objects from Streamlit file_uploader.
    
    Returns:
        List of LangChain Document objects (split into chunks).
    """
    docs = []
    max_file_size = 10 * 1024 * 1024  # 10MB limit to avoid memory issues

    for uploaded_file in uploaded_files:
        # Check file size
        if uploaded_file.size > max_file_size:
            st.warning(f"File {uploaded_file.name} exceeds 10MB limit and will be skipped.")
            continue

        temp_path = None
        try:
            # Create temporary file for PDF
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.read())
                temp_path = temp_file.name
            
            # Load PDF
            st.write(f"Processing {uploaded_file.name}...")
            loader = PyPDFLoader(temp_path)
            loaded_docs = loader.load()
            docs.extend(loaded_docs)
        
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")
            continue
        finally:
            # Clean up temporary file
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except Exception as e:
                    st.warning(f"Failed to delete temporary file {temp_path}: {str(e)}")

    if not docs:
        st.warning("No documents were successfully loaded.")
        return []

    # Split documents
    try:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        split_docs = text_splitter.split_documents(docs)
        st.write(f"Split {len(docs)} documents into {len(split_docs)} chunks.")
        return split_docs
    except Exception as e:
        st.error(f"Error splitting documents: {str(e)}")
        return []