from langchain_text_splitters import RecursiveCharacterTextSplitter 

def split_document(docs,chunk_size,chunk_overlap):
    spiltter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap) 
    return spiltter.split_documents(docs)