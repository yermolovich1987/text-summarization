# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

# from langchain.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings.sentence_transformer import (
    SentenceTransformerEmbeddings
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_community.llms import GPT4All
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.globals import set_verbose, set_debug

# Chat Prompt templates for dynamic values
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)
from langchain_core.prompts import PromptTemplate

from langchain.chains.summarize import load_summarize_chain

import chromadb
from chromadb.config import Settings

import os

from pytube import YouTube
import moviepy.editor as mp

from youtube_transcript_api import YouTubeTranscriptApi

import whisper

# using time module
import time

# Use a pipeline as a high-level helper
from transformers import pipeline
from huggingface_hub import login

from prompts.initial import INITIAL_MAP_PROMPT_TEMPLATE, INITIAL_REDUCE_PROMPT_TEMPLATE, MAP_PROMPT_TEMPLATE_v1, \
    REDUCE_PROMPT_TEMPLATE_v1, OOTB_PROMPT, OOTB_PROMPT_TRANSLATE


def print_text_from_file(file_name):
    file = open(file_name, "r")
    text = file.read()
    file.close()

    # Use a breakpoint in the code line below to debug your script.
    print(f'Loaded text from file, {text}')
    return text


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


def load_and_split_documents_v2(path_to_file: str):
    loader = TextLoader(path_to_file)
    documents = loader.load()
    print(f'Loaded {len(documents)} documents, {documents}')

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=1024, chunk_overlap=0
    )
    # Loading data from into VectorStore
    # text_splitter = RecursiveCharacterTextSplitter(
    #     chunk_size=1000,
    #     chunk_overlap=200
    # )
    texts = text_splitter.split_documents(documents)

    print(f'Splitted documents count: {len(texts)}')
    return texts


def generate_summary_via_staff_chain(path_to_file: str):
    file_name = os.path.basename(path_to_file).split('/')[-1]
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
        documents = load_and_split_documents_v1(path_to_file)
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


def generate_summary_via_map_reduce_chain(path_to_file: str):
    file_name = os.path.basename(path_to_file).split('/')[-1]
    print(f'Extracted file name {file_name}')

    llm = GPT4All(
        model="/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf",
        verbose=True,
        max_tokens=10000,
        backend="gptj",
        device="gpu",
        n_threads=8)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

    # Start definition of chains
    # system_message_prompt_map = SystemMessagePromptTemplate.from_template(INITIAL_MAP_PROMPT_TEMPLATE)
    # system_message_prompt_map = SystemMessagePromptTemplate.from_template(MAP_PROMPT_TEMPLATE_v1)

    # human_template = "Transcript: {text}"  # Simply just pass the text as a human message
    # human_message_prompt_map = HumanMessagePromptTemplate.from_template(human_template)
    #
    # chat_prompt_map = ChatPromptTemplate.from_messages(messages=[system_message_prompt_map, human_message_prompt_map])

    # system_message_prompt_map = SystemMessagePromptTemplate.from_template(INITIAL_REDUCE_PROMPT_TEMPLATE)
    # system_message_prompt_map = SystemMessagePromptTemplate.from_template(REDUCE_PROMPT_TEMPLATE_v1)

    # human_template = "Transcript: {text}"  # Simply just pass the text as a human message
    # human_message_prompt_map = HumanMessagePromptTemplate.from_template(human_template)
    #
    # chat_prompt_combine = ChatPromptTemplate.from_messages(
    #     messages=[system_message_prompt_map, human_message_prompt_map])

    chain = load_summarize_chain(llm,
                                 chain_type="map_reduce",
                                 map_prompt=PromptTemplate(template=OOTB_PROMPT, input_variables=["text"]),
                                 combine_prompt=PromptTemplate(template=OOTB_PROMPT_TRANSLATE,
                                                               input_variables=["text"]),
                                 verbose=True,
                                 token_max=5000
                                 )

    documents = load_and_split_documents_v2(path_to_file)
    # TODO read about details of how token_max works
    topics_found = chain.run({"input_documents": documents, 'token_max': 2048})
    print(f'Response from LLM: {topics_found}')
    store_text_into_file(f'./llm_results/{file_name}_{time.time_ns()}', topics_found)


def generate_summary_via_map_transformers(path_to_file: str):
    # login()
    loader = TextLoader(path_to_file)
    documents = loader.load()

    messages = [
        {"role": "system",
         "content": "You are professional editor and translator, please provide a concise summarize of the text in czech language",
         "role": "user",
         "content": f"Text to summarize:'''\n{documents}\n'''"},
    ]
    pipe = pipeline("text-generation", model="CohereForAI/aya-23-8B", max_length=10000)
    print(
        f"#####   Start executing the pipeline, env variable os.environ['PYTORCH_ENABLE_MPS_FALLBACK']={os.environ['PYTORCH_ENABLE_MPS_FALLBACK']}")
    result = pipe(messages)
    print(f'#####   Response from LLM: {result}')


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
    store_text_into_file(path_to_output_file, result["text"])


def store_text_into_file(path_to_output_file, result):
    file = open(path_to_output_file, "w")
    file.write(result)
    file.close()


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    # testFile = "/Users/dmytro_iermolovych/programming/video_summarization/transcript/youtube/5dYghD5-bXw.txt"
    testFile = "./transcripts/youtube/2qiVDb2s9qE.txt"
    # loadedText = print_text_from_file(testFile)

    # generate_summary_via_staff_chain(testFile)
    # generate_summary_via_map_reduce_chain(testFile)
    generate_summary_via_map_transformers(testFile)

    youtube_video_id = "2qiVDb2s9qE"
    youtube_video_url = f'https://www.youtube.com/watch?v={youtube_video_id}'
    extracted_audio_file = f'downloaded_files/youtube/{youtube_video_id}.mp3'
    extracted_subtitles_file = f'downloaded_files/youtube/{youtube_video_id}.txt'

    transcript_output_file = f'transcripts/youtube/{youtube_video_id}.txt'

    # download_youtube_audio(youtube_video_url, extracted_audio_file)
    # load_transcript(youtube_video_id, extracted_subtitles_file)
    # transcribe_audio(extracted_audio_file, transcript_output_file)
