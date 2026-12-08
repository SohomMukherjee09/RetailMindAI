from ingestion.loaders import load_data 
from config.settings import doc_path
def ingestion_pipeline():
    docs = load_data(doc_path)
    print(len(docs))
ingestion_pipeline()