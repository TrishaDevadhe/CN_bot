
from load_company_data import load_company_documents


def split_company_documents():
    chunks = load_company_documents()
    print("Total chunks created:", len(chunks))

    for index, chunk in enumerate(chunks[:3], start=1):
        print(f"\n--- Chunk {index} ---")
        print("Source:", chunk.metadata["source"])
        print("Section:", chunk.metadata.get("section"))
        print("Content:")
        print(chunk.page_content[:300])


if __name__ == "__main__":
    split_company_documents()
