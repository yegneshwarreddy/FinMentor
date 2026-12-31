from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from src.config import (
    VECTORSTORE_PATH, COLLECTION_NAME,
    OLLAMA_BASE_URL, OLLAMA_MODEL, TOP_K
)


def get_retriever():
    embeddings = OllamaEmbeddings(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL
    )
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=VECTORSTORE_PATH,
        embedding_function=embeddings
    )
    return vectorstore.as_retriever(search_kwargs={"k": TOP_K})