from retriever import retrieve, expand_context
from config import SIMILARITY_THRESHOLD, client
from verifier import verify_answer


def chat(question):

    retrieved_chunks = retrieve(question)

    if not retrieved_chunks:
        return {
            "answer": "No relevant documents were found.",
            "sources": [],
            "verification": None,
        }

    print("Top Score:", retrieved_chunks[0]["score"])

    if retrieved_chunks[0]["score"] < SIMILARITY_THRESHOLD:
        return {
            "answer": "I couldn't find relevant information in the indexed documents.",
            "sources": [],
            "verification": None,
        }

    chunks = expand_context(
        retrieved_chunks,
        window=1,
    )

    context = "\n\n".join(
        chunk["text"]
        for chunk in chunks
    )

    prompt = f"""
You are a retrieval-augmented AI assistant.

Use ONLY the retrieved context below to answer the user's question.

If the context partially answers the question, provide the best possible answer using only that information.

If the context contains no relevant information, reply exactly:

"I don't know based on the provided documents."

Do NOT use outside knowledge.
Do NOT invent facts.
Keep the answer concise and factual.

Context:
{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
    )

    verification = verify_answer(
        question,
        context,
        response.text,
    )

    return {
        "answer": response.text,
        "sources": chunks,
        "verification": verification,
    }


if __name__ == "__main__":

    while True:

        question = input("You: ")

        if question.lower() == "exit":
            break

        result = chat(question)

        print("\nBot:\n")
        print(result["answer"])

        if result["sources"]:

            print("\nSources")
            print("-" * 60)

            seen = set()

            for source in result["sources"]:

                key = (
                    source["document"],
                    source["page"],
                )

                if key in seen:
                    continue

                seen.add(key)

                print(f"{source['document']} (Page {source['page']})")

                if "score" in source:
                    print(f"Similarity : {source['score']:.3f}")

                print()

        if result["verification"] is not None:

            print("Verification")
            print("-" * 40)

            if result["verification"].verified:
                print("✅ Supported")
            else:
                print("❌ Unsupported")

            print(result["verification"].reason)

        print()