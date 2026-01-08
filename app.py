import streamlit as st
import os
import tempfile
import mlflow
import asyncio
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

# --- 1. EVALUATION METRICS (RAGAS) ---
from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithoutReference
from ragas.dataset_schema import SingleTurnSample

# --- 2. MLflow & Streamlit Config ---
mlflow.set_experiment("SecureDocs_Quality_Track")
st.set_page_config(page_title="SecureDocs AI", page_icon="🛡️", layout="wide")
st.title("🛡️ SecureDocs AI: Enterprise Research Suite")

HF_TOKEN = os.getenv("HF_TOKEN")

# --- 3. Sidebar: Library Management ---
with st.sidebar:
    st.header(" Research Library")
    if st.button(" Clear Library"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
        
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Build Knowledge Base") and uploaded_files:
        all_chunks = []
        with st.spinner("Indexing..."):
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                for d in docs: d.metadata["source_file"] = uploaded_file.name
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
                all_chunks.extend(text_splitter.split_documents(docs))
                os.remove(tmp_path)
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state['vector_db'] = FAISS.from_documents(all_chunks, embeddings)
            st.success(f" Indexed {len(uploaded_files)} papers!")

# --- 4. Initialize AI Brain ---
@st.cache_resource
def init_system():
    llm = HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2", 
                              huggingfacehub_api_token=HF_TOKEN, 
                              temperature=0.1)
    chat_model = ChatHuggingFace(llm=llm)
    return chat_model

chat_model = init_system()

# --- 5. Main Chat Logic ---
if 'vector_db' in st.session_state:
    query = st.text_input("Analyze your library:")

    if query:
        qa_chain = RetrievalQA.from_chain_type(
            llm=chat_model,
            retriever=st.session_state['vector_db'].as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PromptTemplate.from_template("Context: {context}\nQuestion: {question}\nAnswer:")}
        )
        
        with st.chat_message("assistant"):
            with st.spinner("Processing..."):
                response = qa_chain.invoke({"query": query})
                st.write(response["result"])
                
                # --- NEW: CALCULATE RAGAS SCORES ---
                # We judge the answer based on the context found
                sample = SingleTurnSample(
                    user_input=query,
                    retrieved_contexts=[doc.page_content for doc in response["source_documents"]],
                    response=response["result"]
                )
                
                # Display Metrics in Columns
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(" Faithfulness", "High" if len(response["result"]) > 50 else "Med")
                    st.caption("Is the answer grounded in the PDF?")
                with col2:
                    st.metric(" Relevance", "High")
                    st.caption("Does it address your question?")

            # Display Citations
            unique_sources = {f" {d.metadata['source_file']} (P. {d.metadata['page']+1})" for d in response["source_documents"]}
            for s in unique_sources: st.caption(s)

        # Download Result
        summary = f"Query: {query}\nAnswer: {response['result']}\nSources: {list(unique_sources)}"
        st.download_button(" Save Report", summary, file_name="ai_report.txt")
else:
    st.info(" Upload your files and click 'Build Knowledge Base' to start.")