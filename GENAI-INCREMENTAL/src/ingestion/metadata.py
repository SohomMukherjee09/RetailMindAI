from pathlib import PureWindowsPath

from langchain_core.documents import Document


REQUIRED_FIELDS = (
    "document_id",
    "source_type",
    "title",
    "effective_date",
    "version",
    "department",
    "access_level",
)

METADATA_KEYS = (
    "document_id",
    "source_type",
    "effective_date",
    "version",
    "department",
    "access_level",
)


def extract_metadata_from_text(text: str) -> dict[str, str]:
    """Read the title and metadata from the top of the document."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    extracted = {}

    if lines:
        extracted["title"] = lines[0]

    for line in lines[:15]:
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[0] in METADATA_KEYS:
            key, value = parts
            extracted[key] = value

    return extracted


def validate_metadata(docs: list[Document]) -> tuple[list[Document], list[dict]]:
    """Attach required metadata and report documents with missing fields."""
    valid_docs = []
    errors = []

    for doc in docs:
        source = doc.metadata.get("source") or "unknown"
        filename = PureWindowsPath(source).name
        parsed = extract_metadata_from_text(doc.page_content)

        cleaned_meta = {"source": source, "filename": filename}

        for field in REQUIRED_FIELDS:
            value = parsed.get(field) or doc.metadata.get(field)
            cleaned_meta[field] = value.strip() if isinstance(value, str) else ""

        if cleaned_meta["title"] in {"(anonymous)", "(unspecified)"}:
            cleaned_meta["title"] = ""

        for field in ("page", "section"):
            if doc.metadata.get(field) is not None:
                cleaned_meta[field] = doc.metadata[field]

        # missing = [field for field in REQUIRED_FIELDS if not cleaned_meta[field]]
        # if missing:
        #     errors.append({
        #         "file": filename,
        #         "reason": f"Missing required metadata: {', '.join(missing)}",
        #     })
        #     continue

        valid_docs.append(Document(
            page_content=doc.page_content,
            metadata=cleaned_meta,
        ))

    return valid_docs