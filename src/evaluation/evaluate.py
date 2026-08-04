import json
import time
from pathlib import Path
import csv

from src.retriever import retrieve
from src.config import MMR_TOP_K, RETRIEVAL_TOP_K

def load_dataset():

    dataset_path = Path(__file__).parent / "dataset.json"

    with open(
        dataset_path,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)
    
    
def evaluate_question(sample):

    start = time.perf_counter()

    results = retrieve(
        sample["question"],
        k=RETRIEVAL_TOP_K,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    return results, latency_ms    


def compute_metrics(
    sample,
    retrieved_chunks,
):
    """
    Compute retrieval metrics for a single query.
    """

    expected_document = sample["document"]
    expected_page = sample["page"]

    retrieved_documents = []
    seen_documents = set()

    for chunk in retrieved_chunks:

        document = chunk["document"]

        if document not in seen_documents:
            retrieved_documents.append(document)
            seen_documents.add(document)

    # Recall@K
    recall = int(expected_document in retrieved_documents)

    # Mean Reciprocal Rank (MRR)
    rank = -1
    mrr = 0.0

    if recall:

        rank = (
            retrieved_documents.index(expected_document)
            + 1
        )

        mrr = 1.0 / rank

    # Page Hit (allow ±1 page because of parent expansion)
    page_hit = False

    for chunk in retrieved_chunks:

        if (
            chunk["document"] == expected_document
            and abs(chunk["page"] - expected_page) <= 1
        ):
            page_hit = True
            break

    return {
        "id": sample["id"],
        "question": sample["question"],
        "expected_document": expected_document,
        "expected_page": expected_page,
        "retrieved_documents": ";".join(retrieved_documents),
        "rank": rank,
        "recall": recall,
        "mrr": mrr,
        "page_hit": int(page_hit),
    }


        


def save_results(results):

    output_path = Path(__file__).parent / "results.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output_path}")      
    
      
def print_summary(results):

    total = len(results)

    recall = sum(
        result["recall"]
        for result in results
    ) / total

    page_hit = sum(
        result["page_hit"]
        for result in results
    ) / total

    mrr = sum(
        result["mrr"]
        for result in results
    ) / total

    latency = sum(
        result["latency_ms"]
        for result in results
    ) / total

    print("\n" + "=" * 50)
    print("Evaluation Summary")
    print("=" * 50)

    print(f"Queries           : {total}")
    print(f"Recall@{MMR_TOP_K}      : {recall:.2%}")
    print(f"Page Hit Rate     : {page_hit:.2%}")
    print(f"MRR               : {mrr:.3f}")
    print(f"Avg Latency (ms)  : {latency:.2f}")        
    failed = [
        result
        for result in results
        if result["recall"] == 0
    ]

    if failed:

        print("\nFailed Queries")
        print("-" * 50)

        for result in failed:

            print(f"Question : {result['question']}")
            print(f"Expected : {result['expected_document']}")
            print(f"Rank     : {result['rank']}")
            print()    
        
        
def main():

    print("Loading dataset...")

    dataset = load_dataset()

    results = []

    for i, sample in enumerate(dataset, start=1):

        print(f"[{i}/{len(dataset)}] {sample['question']}")

        retrieved_chunks, latency = evaluate_question(sample)

        metrics = compute_metrics(
            sample,
            retrieved_chunks,
        )

        metrics["latency_ms"] = latency

        results.append(metrics)

    save_results(results)

    print_summary(results)
            
if __name__ == "__main__":
    main()        