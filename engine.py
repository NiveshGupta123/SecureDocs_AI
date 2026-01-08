import os
import mlflow
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
# NEW IMPORT: Using FAISS instead of Chroma
from langchain_community.vectorstores import FAISS

mlflow.set_experiment("SecureDocs_RAG")

def process_pdf(file_path):
    with mlflow.start_run(run_name="PDF_Indexing_FAISS"):
        loader = PyPDFLoader(file_path)
        pages = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(pages)
        
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # FAISS stores the data in memory and allows us to save it locally
        vector_db = FAISS.from_documents(chunks, embeddings)
        
        # Save the FAISS index to a local folder
        vector_db.save_local("faiss_index")
        
        mlflow.log_param("chunk_size", 500)
        mlflow.log_param("total_chunks", len(chunks))
        
        print(f" Success! FAISS index created and saved to 'faiss_index' folder.")
        return vector_db

if __name__ == "__main__":
    if os.path.exists("data/sample.pdf"):
        process_pdf("data/sample.pdf")
    else:
        print(" Error: Please put a PDF named 'sample.pdf' in your 'data' folder!")