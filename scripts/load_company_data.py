import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_STRUCTURED_DOCUMENT_SIZE = 1200
DERIVED_JSON_FILES = {
    "company_data.json",
    "employee_directory.json",
}
AUDIT_TEXT_FILES = {
    "extraction_audit.txt",
}
PARENT_METADATA_FIELDS = {
    "company_name",
    "legal_entity_name",
    "timestamp",
    "created_at",
    "updated_at",
    "source",
    "source_file",
}
PARENT_SEARCH_FIELDS = {
    "company_name",
    "legal_entity_name",
}


def _relative_source(path):
    return path.relative_to(BASE_DIR).as_posix()


def _structured_documents(value, source, section=(), context=(), metadata_context=()):
    if isinstance(value, dict):
        nested_values = {
            key: child
            for key, child in value.items()
            if isinstance(child, (dict, list))
        }
        serialized = json.dumps(value, ensure_ascii=False, indent=2)

        if not nested_values or len(serialized) <= MAX_STRUCTURED_DOCUMENT_SIZE:
            section_name = " / ".join(section) or "root"
            context_text = "\n".join(context)
            content = f"Section: {section_name}\n"
            if context_text:
                content += f"Related fields:\n{context_text}\n"
            content += serialized
            parent_metadata = "\n".join(metadata_context)
            yield Document(
                page_content=content,
                metadata={
                    "source": source,
                    "section": section_name,
                    "source_kind": "structured",
                    "source_quality": 1.0,
                    "parent_metadata": parent_metadata,
                },
            )
            return

        scalar_items = tuple(
            (key, f"{key}: {json.dumps(child, ensure_ascii=False)}")
            for key, child in value.items()
            if not isinstance(child, (dict, list))
        )
        scalar_context = tuple(
            item
            for key, item in scalar_items
            if (
                key.casefold() not in PARENT_METADATA_FIELDS
                or key.casefold() in PARENT_SEARCH_FIELDS
            )
        )
        scalar_metadata = tuple(
            item
            for key, item in scalar_items
            if key.casefold() in PARENT_METADATA_FIELDS
        )
        child_context = context + scalar_context
        child_metadata = metadata_context + scalar_metadata
        for key, child in nested_values.items():
            yield from _structured_documents(
                child,
                source,
                section + (str(key),),
                child_context,
                child_metadata,
            )
        return

    if isinstance(value, list):
        if value and all(not isinstance(child, (dict, list)) for child in value):
            section_name = " / ".join(section) or "root"
            context_text = "\n".join(context)
            content = f"Section: {section_name}\n"
            if context_text:
                content += f"Related fields:\n{context_text}\n"
            content += f"Values: {json.dumps(value, ensure_ascii=False)}"
            parent_metadata = "\n".join(metadata_context)
            yield Document(
                page_content=content,
                metadata={
                    "source": source,
                    "section": section_name,
                    "source_kind": "structured",
                    "source_quality": 1.0,
                    "parent_metadata": parent_metadata,
                },
            )
            return

        for index, child in enumerate(value):
            yield from _structured_documents(
                child,
                source,
                section + (f"item {index + 1}",),
                context,
                metadata_context,
            )
        return

    if value is None:
        return

    section_name = " / ".join(section) or "root"
    context_text = "\n".join(context)
    content = f"Section: {section_name}\n"
    if context_text:
        content += f"Related fields:\n{context_text}\n"
    content += json.dumps(value, ensure_ascii=False)
    yield Document(
        page_content=content,
        metadata={
            "source": source,
            "section": section_name,
            "source_kind": "structured",
            "source_quality": 1.0,
        },
    )


def _text_documents(text, source, section="text", source_kind="text", source_quality=1.0):
    text = text.strip()
    if not text:
        return []

    document = Document(
        page_content=text,
        metadata={
            "source": source,
            "section": section,
            "source_kind": source_kind,
            "source_quality": source_quality,
        },
    )
    return _split_document(document)


def _split_document(document):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "; ", ". ", " ", ""],
    )
    chunks = splitter.split_documents([document])
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks


def _load_raw_ocr_documents(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    documents = []
    for screenshot in data.get("screenshots", []):
        text = screenshot.get("extracted_text", "")
        source_name = screenshot.get("source_file", "unknown")
        documents.extend(
            _text_documents(
                text,
                source=_relative_source(path),
                section=source_name,
                source_kind="ocr",
                source_quality=0.8,
            )
        )
    return documents


def load_company_documents():
    documents = []

    for path in sorted(DATA_DIR.rglob("*.json")):
        if "uploads" in path.relative_to(DATA_DIR).parts:
            continue
        if path.name == "company_data_raw.json":
            documents.extend(_load_raw_ocr_documents(path))
            continue
        if path.name in DERIVED_JSON_FILES:
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        for document in _structured_documents(
            data,
            source=_relative_source(path),
        ):
            documents.extend(_split_document(document))

    for path in sorted(DATA_DIR.rglob("*.txt")):
        relative_parts = path.relative_to(DATA_DIR).parts
        if "uploads" in relative_parts:
            continue
        if path.name in AUDIT_TEXT_FILES:
            continue
        is_derived_ocr = "processed" in relative_parts
        documents.extend(
            _text_documents(
                path.read_text(encoding="utf-8"),
                source=_relative_source(path),
                source_kind="derived_ocr" if is_derived_ocr else "text",
                source_quality=0.7 if is_derived_ocr else 1.0,
            )
        )

    return documents


def load_employee_documents():
    path = DATA_DIR / "workers_info.txt"
    return _text_documents(
        path.read_text(encoding="utf-8"),
        source=_relative_source(path),
    )


if __name__ == "__main__":
    docs = load_company_documents()
    print("Documents loaded successfully!")
    print("Total chunks:", len(docs))

    for index, doc in enumerate(docs[:10], start=1):
        print(f"\nChunk {index}")
        print("Source:", doc.metadata["source"])
        print("Section:", doc.metadata.get("section"))
        print("Content length:", len(doc.page_content))
        print("Preview:", doc.page_content[:200])
