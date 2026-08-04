from retriever import retrieve
from config import client


def chat(question):

    chunks = retrieve(question)

    context = "\n\n".join(
        chunk["text"]
        for chunk in chunks
    )

    prompt = f"""
You are a retrieval-augmented AI assistant.

Answer ONLY using the provided context.

If the retrieved context does not contain enough information to answer the question, reply exactly with:

"I don't know based on the provided documents."

Do not use outside knowledge.
Do not make assumptions.
Keep the answer concise and factual."

Context:
{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
    )

    return {
        "answer": response.text,
        "sources": chunks
    }



if __name__ == "__main__":

    while True:

        question = input("You: ")

        if question.lower() == "exit":
            break

        result = chat(question)

        print()

        print("Bot:\n", result["answer"])

        print("\nSources")
        print("-" * 80)
        
        for source in result["sources"]:
            print(f"Source : {source['document']}\n")
            print(f"Page   : {source['page']}\n")
            print(f"score  : {source['score']:.3f}\n")