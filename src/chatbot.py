from src.retriever import retrieve, expand_context
from src.config import SIMILARITY_THRESHOLD, client
from src.verifier import verify_answer
from src.config import PARENT_WINDOW,LLM_MODEL
from src.prompt_builder import build_answer_prompt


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
        window=PARENT_WINDOW,
    )

    context = "\n\n".join(
        chunk["text"]
        for chunk in chunks
    )

    prompt = build_answer_prompt(
        question=question,
        context=context,
    )

    response = client.models.generate_content(
        model=LLM_MODEL,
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