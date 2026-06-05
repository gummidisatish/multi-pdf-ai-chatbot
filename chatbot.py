from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

llm = ChatOllama(
    model="deepseek-r1:8b",
    temperature=0.7
)

chat_history = [
    SystemMessage(
        content="""
        You are a helpful AI assistant.

        Rules:
        - Always respond in English.
        - Never respond in Japanese, Chinese, or any other language unless explicitly asked.
        - Give clear and detailed answers.
        - Help with programming, AI, ML, databases, and general questions.
        """
    )
]

print("🤖 AI Chatbot Started")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    chat_history.append(
        HumanMessage(content=user_input)
    )

    response = llm.invoke(chat_history)

    print("\nBot:", response.content)
    print()

    chat_history.append(
        AIMessage(content=response.content)
    )