from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader


def load_and_split_documents_v1(path_to_file: str):
    loader = TextLoader(path_to_file)
    documents = loader.load()
    print(f'Loaded {len(documents)} documents, {documents}')

    # Loading data from into VectorStore
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)

    print(f'Splitted documents count: {len(texts)}')
    return texts


def load_and_split_documents_v2(path_to_file: str, chunk_size: int):
    loader = TextLoader(path_to_file)
    documents = loader.load()
    print(f'Loaded {len(documents)} documents, {documents}')

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size, chunk_overlap=0
    )

    texts = text_splitter.split_documents(documents)

    print(f'Splitted documents count: {len(texts)}')
    return texts


def load_and_split_documents_v2(path_to_file: str, chunk_size: int, chunk_overlap: int):
    loader = TextLoader(path_to_file)
    documents = loader.load()
    print(f'Loaded {len(documents)} documents, {documents}')

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    texts = text_splitter.split_documents(documents)

    print(f'Splitted documents count: {len(texts)}')
    return texts
