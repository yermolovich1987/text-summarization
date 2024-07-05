# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

from langchain.chains import RetrievalQA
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
from langchain.globals import set_verbose, set_debug

import chromadb
from chromadb.config import Settings

import os


def print_hi(file_name):
    file = open(file_name, "r")
    text = file.read()
    file.close()

    # Use a breakpoint in the code line below to debug your script.
    print(f'Loaded text from file, {text}')
    return text


# def qa_chain(llm, vector_db, question):
#     return RetrievalQA.from_chain_type(
#         llm=llm,
#         retriever=db.as_retriever(), chain_type="stuff",
#         chain_type_kwargs={"prompt": question},
#         return_source_documents=True
#     )


def load_and_split_documents(file_name: str):
    loader = TextLoader(testFile)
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

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    testFile = "/Users/dmytro_iermolovych/programming/video_summarization/transcript/youtube/5dYghD5-bXw.txt"
    # loadedText = print_hi(testFile)

    file_name = os.path.basename(testFile).split('/')[-1]
    print(f'Extracted file name {file_name}')

    # loader = TextLoader(testFile)
    # documents = loader.load()
    # print(f'Loaded {len(documents)} documents, {documents}')
    #
    # # Loading data from into VectorStore
    # text_splitter = RecursiveCharacterTextSplitter(
    #     chunk_size=1000,
    #     chunk_overlap=200
    # )
    # texts = text_splitter.split_documents(documents)
    #
    # print(f'Splitted documents count: {len(texts)}')

    # create the open-source embedding function
    embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    path = './chroma'
    settings = Settings(
        persist_directory=path,
        anonymized_telemetry=False
    )
    client = chromadb.PersistentClient(settings=settings, path=path)

    vectordb = Chroma(
        collection_name=file_name,
        client=client,
        embedding_function=embedding_function
    )

    print(f'Number of documents in the collection {file_name} is: {vectordb._collection.count()}')

    if (vectordb._collection.count() == 0):
        documents = load_and_split_documents(file_name)
        vectordb.add_documents(documents)
        print("### Finished new documents loading")

    # vectordb = Chroma.from_documents(
    #     collection_name=file_name,
    #     client=client,
    #     documents=texts,
    #     embedding=embedding_function
    # )

    fetched_documents = vectordb.as_retriever().get_relevant_documents("")
    print(f'Documents count in vector DB: {len(fetched_documents)}')

    # Instantiate the model. Callbacks support token-wise streaming
    callbacks = [StreamingStdOutCallbackHandler()]
    llm = GPT4All(
        model="/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf",
        verbose=True,
        max_tokens=2048,
        backend="gptj",
        device="gpu",
        n_threads=8)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

    from langchain.prompts import PromptTemplate

    prompt_template = """Write a concise summary of the following in Czech Language.: "{context}". Consize summary in Czech Language: """
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    from langchain.chains import RetrievalQA

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectordb.as_retriever(), chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )

    response = qa_chain("please summarize this book")
    print(f'Response from LLM: {response}')
    print(f"The final result: " + response['result'])
