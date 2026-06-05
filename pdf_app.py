import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Multi-PDF AI Chatbot")
st.write("Upload multiple PDFs and ask questions across all documents.")

st.info(
    """
Try asking:

• Summarize this PDF
• What are the key findings?
• Explain chapter 1
• Compare the uploaded documents
• Give a concise overview
"""
)

st.markdown(
    """
### 🚀 Your AI-powered document assistant

This app helps you upload multiple PDF files and ask intelligent questions.

#### Features
- 📚 Multi-PDF document support
- 🔎 Semantic search using vector embeddings
- 💬 Chat memory for follow-up questions
- 📌 Page-wise source citations
- ⚡ Streaming responses
- 📥 Download chat history
- 🧠 Document comparison support
- ⚙️ Answer style control
- 🔎 Retrieval control
"""
)


llm = ChatOllama(
    model="deepseek-r1:8b",
    temperature=0.3
)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    file_names = [file.name for file in uploaded_files]

    if (
        "processed_files" not in st.session_state
        or st.session_state.processed_files != file_names
    ):

        with st.spinner("Reading PDFs and creating vector database..."):

            all_docs = []

            for uploaded_file in uploaded_files:

                temp_file = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                )

                temp_file.write(uploaded_file.read())
                temp_file.close()

                try:
                    loader = PyPDFLoader(temp_file.name)
                    docs = loader.load()

                except Exception:
                    st.error(
                        "⚠️ Unable to read this PDF. Please upload a valid PDF file."
                    )
                    st.stop()

                for doc in docs:
                    doc.metadata["source"] = uploaded_file.name
                    doc.page_content = f"""
DOCUMENT NAME: {uploaded_file.name}

{doc.page_content}
"""

                all_docs.extend(docs)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(all_docs)

            try:
                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings
                )

            except Exception:
                st.error(
                    "⚠️ Failed to create vector database. Make sure Ollama is running and `nomic-embed-text` is installed."
                )
                st.stop()

            st.session_state.vectorstore = vectorstore
            st.session_state.messages = []
            st.session_state.processed_files = file_names
            st.session_state.total_pages = len(all_docs)
            st.session_state.total_chunks = len(chunks)

        st.success(f"Processed {len(uploaded_files)} PDF(s) successfully!")

    with st.sidebar:

        st.header("📚 Uploaded PDFs")

        for name in file_names:
            st.write(f"• {name}")

        st.divider()

        st.subheader("📊 Document Stats")
        st.write(f"PDFs Uploaded: {len(file_names)}")
        st.write(f"Total Pages: {st.session_state.total_pages}")
        st.write(f"Total Chunks: {st.session_state.total_chunks}")

        st.divider()

        st.subheader("⚙️ Answer Settings")

        answer_style = st.selectbox(
            "Choose answer style",
            [
                "Clear and concise",
                "Detailed explanation",
                "Bullet points",
                "Beginner friendly"
            ]
        )

        st.divider()

        st.subheader("🔎 Retrieval Settings")

        num_chunks = st.slider(
            "Chunks to search",
            min_value=2,
            max_value=8,
            value=4
        )

        st.divider()

        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

        st.divider()

        chat_text = ""

        for msg in st.session_state.messages:
            role = "User" if msg["role"] == "user" else "Assistant"
            chat_text += f"{role}: {msg['content']}\n\n"

        st.download_button(
            label="📥 Download Chat",
            data=chat_text,
            file_name="chat_history.txt",
            mime="text/plain"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask something about your PDFs...")

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        try:
            docs = st.session_state.vectorstore.similarity_search(
                question,
                k=num_chunks
            )

        except Exception:
            st.error(
                "⚠️ Unable to search the documents. Please re-upload the PDFs."
            )
            st.stop()

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        chat_history = ""

        for message in st.session_state.messages[-6:]:
            role = "User" if message["role"] == "user" else "Assistant"
            chat_history += f"{role}: {message['content']}\n"

        prompt = f"""
You are an expert AI document analyst.
Always answer in English.

Rules:
- Use the PDF context and recent chat history.
- Follow this answer style: {answer_style}
- If multiple documents are uploaded, mention which document each point comes from.
- When comparing documents, clearly show similarities and differences.
- If the answer is not available in the PDFs, say:
"I could not find this information in the PDFs."

Recent Chat History:
{chat_history}

PDF Context:
{context}

Current Question:
{question}
"""

        sources = sorted(
            set(
                f"{doc.metadata.get('source', 'Unknown PDF')} - Page {doc.metadata.get('page', 0) + 1}"
                for doc in docs
            )
        )

        sources_text = "\n\n**Sources:**\n" + "\n".join(
            [f"- {source}" for source in sources]
        )

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""

            try:
                for chunk in llm.stream(prompt):
                    if chunk.content:
                        full_response += chunk.content
                        response_placeholder.markdown(full_response)

            except Exception:
                st.error(
                    "⚠️ Unable to generate response. Please make sure Ollama is running and DeepSeek-R1 is installed."
                )
                st.stop()

            final_answer = full_response + sources_text
            response_placeholder.markdown(final_answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_answer
            }
        )

else:
    st.info("Please upload one or more PDFs to start chatting.")


st.divider()

st.caption(
    "Built with ❤️ using LangChain, Ollama, DeepSeek-R1 and Streamlit"
)