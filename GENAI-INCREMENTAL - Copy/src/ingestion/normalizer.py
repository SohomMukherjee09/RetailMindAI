from langchain_core.documents import Document


def normalise_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def normalise_documents(docs: list[Document]) -> list[Document]:
    normalised = []


    for doc in docs:
        cleaned = normalise_text(doc.page_content)
        if not cleaned:
            continue
        normalised.append(
            Document(
                page_content=cleaned,
                metadata=dict(doc.metadata),
            )
        )
    return normalised