import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "data/sample.pdf"
DB_PATH = "chroma_db"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Create vector DB only once
if not os.path.exists(DB_PATH):
    print("Creating vector database...")

    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    print("Vector database created!")

else:
    print("Loading existing vector database...")

    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

llm = ChatOllama(
    model="deepseek-r1:8b",
    temperature=0.3
)

print("\n📄 PDF Chatbot Ready")
print("Type 'exit' to quit\n")

while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    docs = vectorstore.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a PDF assistant.
Always answer in English.

Use only the context below.
Keep the answer clear and concise.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    print("\nBot:", response.content)
    print()