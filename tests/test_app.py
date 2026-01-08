# tests/test_app.py
import pytest
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

def test_vector_db_loading():
    """Test if the FAISS index can be loaded from the local folder."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    # Check if index exists before trying to load
    if os.path.exists("faiss_index"):
        db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        assert db is not None
        print(" FAISS Index Loaded Successfully")
    else:
        pytest.skip("faiss_index not found, skipping local load test")

def test_environment_variables():
    """Ensure the Hugging Face token is available."""
    # This will be crucial for the CI/CD 'Robot' later
    token = os.getenv("HF_TOKEN")
    assert token is not None, "HF_TOKEN environment variable is missing!"