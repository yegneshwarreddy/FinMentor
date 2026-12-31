from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from src.config import (
    DATA_PATH, VECTORSTORE_PATH,
    COLLECTION_NAME, OLLAMA_BASE_URL, OLLAMA_MODEL
)
from rich import print


def ingest_documents():
    print("[bold green]Loading Varsity documents...[/bold green]")
    loader = PyPDFDirectoryLoader(DATA_PATH)
    raw_docs = loader.load()
    print(f"  Loaded [cyan]{len(raw_docs)}[/cyan] pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"  Split into [cyan]{len(chunks)}[/cyan] chunks")

    embeddings = OllamaEmbeddings(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL
    )

    print("[bold green]Building vector store...[/bold green]")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=VECTORSTORE_PATH
    )
    print(f"[bold green]Done! Vector store saved to {VECTORSTORE_PATH}[/bold green]")
    return vectorstore


if __name__ == "__main__":
    ingest_documents()