import argparse
import json


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the company retriever's selected chunks and scores."
    )
    parser.add_argument("question", help="The question to retrieve for.")
    question = parser.parse_args().question

    from rag_chatbot import retriever

    results = retriever.invoke(question)
    output = [
        {
            "rank": rank,
            "retrieval_score": document.metadata.get("retrieval_score"),
            "source": document.metadata.get("source"),
            "section": document.metadata.get("section"),
            "debug": document.metadata.get("retrieval_debug", {}),
            "content": document.page_content,
        }
        for rank, document in enumerate(results, start=1)
    ]
    print(json.dumps(output, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
