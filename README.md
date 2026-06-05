# 📄 Multi-PDF AI Chatbot

A local AI-powered Multi-PDF Chatbot built using LangChain, Ollama, DeepSeek-R1, ChromaDB, and Streamlit.

This app allows users to upload multiple PDF files and ask questions across all documents using Retrieval-Augmented Generation (RAG).

## 🚀 Features

- Upload multiple PDF files
- Ask questions about uploaded documents
- Multi-document comparison support
- Source citations with PDF name and page number
- Chat memory for follow-up questions
- Streaming responses
- Answer style control
- Retrieval control
- Download chat history
- Dark modern UI
- Runs locally using Ollama

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Ollama
- DeepSeek-R1
- ChromaDB
- Nomic Embeddings
- PyPDF

## 📂 Project Structure

```text
langchain-chatbot/
│
├── pdf_app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
└── venv/