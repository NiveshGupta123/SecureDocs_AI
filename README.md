# 🛡️ SecureDocs AI: Enterprise Research Suite
![SecureDocs Banner](https://img.shields.io/badge/AI-RAG_Suite-blue?style=for-the-badge&logo=probot)
![Build Status](https://img.shields.io/badge/Build-Passing-brightgreen?style=for-the-badge&logo=githubactions)
![Framework](https://img.shields.io/badge/LangChain-Enabled-orange?style=for-the-badge)

SecureDocs AI is a professional AI tool that lets you talk to multiple PDF research papers at once. Instead of reading hundreds of pages, you can ask questions and get answers with exact page citations.

## ✨ Key Features
* **Multi-PDF Support**: Index and search across a complete library of research papers simultaneously.
* **Automated Citations**: Every answer includes precise source file and page numbers to ensure transparency.
* **Quality Shield (RAGAS)**: Built-in evaluation framework for Faithfulness and Relevance to prevent AI hallucinations.
* **Enterprise CI/CD**: Automated testing pipeline using GitHub Actions to maintain code quality on every push.
* **MLOps Integration**: Comprehensive experiment tracking and prompt logging via MLflow.

## 🛠️ Tech Stack
* **Language**: Python 3.10+
* **AI Framework**: LangChain (To manage the AI conversation)
* **Web Interface**: Streamlit (To create the dashboard you see in the browser)
* **Vector Database**: FAISS (The "memory" that stores your PDF data)
* **LLM**: Mistral-7B (The actual AI model that answers your questions)
* **Evaluation**: RAGAS (The tool that scores the AI's accuracy)

## 📂 Project Structure
```text
SecureDocs_AI/
├── .github/workflows/
│   └── ci.yml           # The "Robot" that runs automated tests
├── tests/
│   └── test_app.py      # The tests that check if the AI is working
├── faiss_index/         # The database folder for your PDFs
├── app.py               # The main file you run to see the app
├── engine.py            # The background code that reads PDFs
├── requirements.txt     # The list of libraries needed to run
└── .gitignore           # The file that keeps your project clean 
```
## 🚀 Installation & Usage Guide

### 1. Setup Environment
Open your terminal in the project folder and run these commands to set up your virtual environment and install the required libraries:
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```
### 2. Set Your API Key
The AI needs your Hugging Face Token to function. Run this command in your terminal (replace `your_token_here` with your actual key):

```bash
set HF_TOKEN=your_token_here
```

### 3. Launch the App
Once your environment is ready and your token is set, start the dashboard by running this command:

```bash
python -m streamlit run app.py
```
## 📖 How to Use
1. **Upload**: Drag and drop your research PDFs into the sidebar.
2. **Build**: Click the **"Build Knowledge Base"** button. This reads the PDFs and saves them into the FAISS memory.
3. **Chat**: Type a question in the chat box to ask things like *"Summarize the main points of this paper."*
4. **Verify**: Check the citations at the bottom of the AI's answer to see the exact page number used.


## 🤖 Automated Quality Checks
To run the test suite locally, use:
```bash
pytest tests/
```
