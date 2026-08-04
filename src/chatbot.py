from retriever import retrieve
from config import client


def chat(question):

    chunks = retrieve(question)

    context = "\n\n".join(
        chunk["text"]
        for chunk in chunks
    )

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context,
reply with "I don't know."

Context:
{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
    )

    return response.text



if __name__ == "__main__":

    while True:

        question = input("You: ")

        if question.lower() == "exit":
            break

        answer = chat(question)

        print()

        print("Bot:", answer)

        print()