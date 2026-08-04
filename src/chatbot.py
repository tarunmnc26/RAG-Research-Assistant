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
    
def format_sources(sources):
    """
    Merge consecutive pages belonging to the same document.
    """

    documents = {}

    for source in sources:

        document = source["document"]
        page = source["page"]

        documents.setdefault(document, set()).add(page)

    formatted = []

    for document, pages in documents.items():

        pages = sorted(pages)

        ranges = []

        start = pages[0]
        end = pages[0]

        for page in pages[1:]:

            if page == end + 1:
                end = page
            else:

                if start == end:
                    ranges.append(f"{start}")
                else:
                    ranges.append(f"{start}-{end}")

                start = end = page

        if start == end:
            ranges.append(f"{start}")
        else:
            ranges.append(f"{start}-{end}")

        formatted.append(
            (
                document,
                ", ".join(ranges),
            )
        )

    return formatted    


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

            for document, pages in format_sources(result["sources"]):

                print(f"{document} (Pages {pages})")

        if result["verification"] is not None:

            print("Verification")
            print("-" * 40)

            if result["verification"].verified:
                print("✅ Supported")
            else:
                print("❌ Unsupported")

            print(result["verification"].reason)

        print()