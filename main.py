# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

# from langchain.chains import RetrievalQA
# from langchain.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.embeddings.sentence_transformer import (
    SentenceTransformerEmbeddings,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_community.llms import GPT4All
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

import chromadb
from chromadb.config import Settings


def print_hi(file_name):
    file = open(file_name, "r")
    text = file.read()
    file.close()

    # Use a breakpoint in the code line below to debug your script.
    print(f'Loaded text from file, {text}')
    return text


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    testFile = "/Users/dmytro_iermolovych/programming/video_summarization/transcript/youtube/5dYghD5-bXw.txt"
    # loadedText = print_hi(testFile)

    loader = TextLoader(testFile)
    documents = loader.load()
    print(f'Loaded {len(documents)} documents, {documents}')

    # Loading data from into VectorStore
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)

    # create the open-source embedding function
    embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    path = './chroma'
    settings = Settings(
        persist_directory=path,
        anonymized_telemetry=False
    )
    client = chromadb.PersistentClient(settings=settings, path=path)

    db = Chroma.from_documents(
        client=client,
        documents=texts,
        embedding=embedding_function
    )

    fetched_documents = db.as_retriever().get_relevant_documents("")
    print(f'Documents count {len(fetched_documents)}')

    # Instantiate the model. Callbacks support token-wise streaming
    callbacks = [StreamingStdOutCallbackHandler()]
    llm = GPT4All(
        model="/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf",
        verbose=True,
        max_tokens=16000,
        backend="gptj",
        device="gpu",
        n_threads=8)

