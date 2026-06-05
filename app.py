import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

# Load Model
llm = ChatOllama(
    model="deepseek-r1:8b",
    temperature=0.7
)

# Page Config
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Chatbot")
st.write("Powered by LangChain + Ollama + DeepSeek")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(
            content="""
            You are a helpful AI assistant.

            Rules:
            - Always respond in English.
            - Never use Japanese, Chinese, or other languages unless asked.
            - Explain concepts clearly.
            - Help with coding, AI, ML, SQL, and general knowledge.
            """
        )
    ]

# Display Previous Messages
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)

    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# User Input
if prompt := st.chat_input("Ask me anything..."):

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    response = llm.invoke(
        st.session_state.messages
    )

    with st.chat_message("assistant"):
        st.markdown(response.content)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )