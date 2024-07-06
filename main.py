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

from pytube import YouTube
import moviepy.editor as mp

from youtube_transcript_api import YouTubeTranscriptApi

import whisper


def print_text_from_file(file_name):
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


def generate_summary_for_file(file_name: str):
    file_name = os.path.basename(testFile).split('/')[-1]
    print(f'Extracted file name {file_name}')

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


def download_youtube_audio(youtube_url, output_path):
    # Create a YouTube object
    yt = YouTube(youtube_url)

    # Select the best audio stream
    audio_stream = yt.streams.filter(only_audio=True).first()

    # Download the audio stream to a temporary file
    audio_stream.download(filename='temp_audio.mp4')

    # Convert the downloaded file to MP3
    clip = mp.AudioFileClip('temp_audio.mp4')
    clip.write_audiofile(output_path)

    # Remove the temporary MP4 file
    clip.close()


def load_transcript(video_id, output_file):
    srt = YouTubeTranscriptApi.get_transcript(video_id)

    with open(output_file, "a") as file:
        for i in srt:
            file.write(i['text'])


def transcribe_audio(path_to_audio, path_to_output_file):
    model = whisper.load_model("large")
    result = model.transcribe(path_to_audio, verbose=True)
    print(result["text"])
    file = open(path_to_output_file, "w")
    file.write(result["text"])
    file.close()


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    testFile = "/Users/dmytro_iermolovych/programming/video_summarization/transcript/youtube/5dYghD5-bXw.txt"
    # loadedText = print_text_from_file(testFile)

    # generate_summary_for_file(testFile)

    youtube_video_id = "2qiVDb2s9qE"
    youtube_video_url = f'https://www.youtube.com/watch?v={youtube_video_id}'
    extracted_audio_file = f'downloaded_files/youtube/{youtube_video_id}.mp3'
    extracted_subtitles_file = f'downloaded_files/youtube/{youtube_video_id}.txt'

    transcript_output_file = f'transcripts/youtube/{youtube_video_id}.txt'

    # download_youtube_audio(youtube_video_url, extracted_audio_file)
    # load_transcript(youtube_video_id, extracted_subtitles_file)
    transcribe_audio(extracted_audio_file, transcript_output_file)
