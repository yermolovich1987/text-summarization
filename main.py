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

# Chat Prompt templates for dynamic values
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)

from langchain.chains.summarize import load_summarize_chain
from langchain.chains import create_extraction_chain

import chromadb
from chromadb.config import Settings

import os

from pytube import YouTube
import moviepy.editor as mp

from youtube_transcript_api import YouTubeTranscriptApi

import whisper

INITIAL_MAP_PROMPT_TEMPLATE = """
    You are a helpful assistant that helps retrieve topics talked about in a podcast transcript in Czech Language
    - Your goal is to extract the topic names and brief 1-sentence description of the topic
    - Topics include:
      - Themes
      - Business Ideas
      - Interesting Stories
      - Money making businesses
      - Quick stories about people
      - Mental Frameworks
      - Stories about an industry
      - Analogies mentioned
      - Advice or words of caution
      - Pieces of news or current events
    - Provide a brief description of the topics after the topic name. Example: 'Topic: Brief Description'
    - Use the same words and terminology that is said in the podcast
    - Do not respond with anything outside of the podcast. If you don't see any topics, say, 'No Topics'
    - Do not respond with numbers, just bullet points
    - Do not include anything about 'Marketing Against the Grain'
    - Only pull topics from the transcript. Do not use the examples
    - Make your titles descriptive but concise. Example: 'Shaan's Experience at Twitch' should be 'Shaan's Interesting Projects At Twitch'
    - A topic should be substantial, more than just a one-off comment
    - The response should be in Czech Language without translation

    % START OF EXAMPLES
     - Sam’s Elisabeth Murdoch Story: Sam got a call from Elizabeth Murdoch when he had just launched The Hustle. She wanted to generate video content.
     - Shaan’s Rupert Murdoch Story: When Shaan was running Blab he was invited to an event organized by Rupert Murdoch during CES in Las Vegas.
     - Revenge Against The Spam Calls: A couple of businesses focused on protecting consumers: RoboCall, TrueCaller, DoNotPay, FitIt
     - Wildcard CEOs vs. Prudent CEOs: However, Munger likes to surround himself with prudent CEO’s and says he would never hire Musk.
     - Chess Business: Priyav, a college student, expressed his doubts on the MFM Facebook group about his Chess training business, mychesstutor.com, making $12.5K MRR with 90 enrolled.
     - Restaurant Refiller: An MFM Facebook group member commented on how they pay AirMark $1,000/month for toilet paper and toilet cover refills for their restaurant. Shaan sees an opportunity here for anyone wanting to compete against AirMark.
     - Collecting: Shaan shared an idea to build a mobile only marketplace for a collectors’ category; similar to what StockX does for premium sneakers.
    % END OF EXAMPLES
    """

INITIAL_REDUCE_PROMPT_TEMPLATE = """
You are a helpful assistant that helps retrieve topics talked about in a podcast transcript
- You will be given a series of bullet topics of topics found
- Your goal is to extract the topic names and brief 1-sentence description of the topic
- Deduplicate any bullet points you see
- Only pull topics from the transcript. Do not use the examples

% START OF EXAMPLES
 - Sam’s Elisabeth Murdoch Story: Sam got a call from Elizabeth Murdoch when he had just launched The Hustle. She wanted to generate video content.
 - Shaan’s Rupert Murdoch Story: When Shaan was running Blab he was invited to an event organized by Rupert Murdoch during CES in Las Vegas.
% END OF EXAMPLES
"""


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


def generate_summary_via_map_reduce_chain(path_to_file: str):
    file_name = os.path.basename(path_to_file).split('/')[-1]
    print(f'Extracted file name {file_name}')

    # create the open-source embedding function
    # embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # path = './chroma'
    # settings = Settings(
    #     persist_directory=path,
    #     anonymized_telemetry=False
    # )
    # client = chromadb.PersistentClient(settings=settings, path=path)
    #
    # vectordb = Chroma(
    #     collection_name=file_name,
    #     client=client,
    #     embedding_function=embedding_function
    # )

    # print(f'Number of documents in the collection {file_name} is: {vectordb._collection.count()}')
    #
    # if (vectordb._collection.count() == 0):
    #     documents = load_and_split_documents(file_name)
    #     vectordb.add_documents(documents)
    #     print("### Finished new documents loading")

    # Instantiate the model. Callbacks support token-wise streaming
    # callbacks = [StreamingStdOutCallbackHandler()]

    llm = GPT4All(
        model="/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf",
        verbose=True,
        max_tokens=4000,
        backend="gptj",
        device="gpu",
        n_threads=8)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

    # Start definition of chains
    system_message_prompt_map = SystemMessagePromptTemplate.from_template(INITIAL_MAP_PROMPT_TEMPLATE)

    human_template = "Transcript: {text}"  # Simply just pass the text as a human message
    human_message_prompt_map = HumanMessagePromptTemplate.from_template(human_template)

    chat_prompt_map = ChatPromptTemplate.from_messages(messages=[system_message_prompt_map, human_message_prompt_map])

    system_message_prompt_map = SystemMessagePromptTemplate.from_template(INITIAL_REDUCE_PROMPT_TEMPLATE)

    human_template = "Transcript: {text}"  # Simply just pass the text as a human message
    human_message_prompt_map = HumanMessagePromptTemplate.from_template(human_template)

    chat_prompt_combine = ChatPromptTemplate.from_messages(
        messages=[system_message_prompt_map, human_message_prompt_map])

    # from langchain.prompts import PromptTemplate
    #
    # prompt_template = """Write a concise summary of the following in Czech Language.: "{context}". Consize summary in Czech Language: """
    # prompt = PromptTemplate(
    #     template=prompt_template,
    #     input_variables=["context", "question"]
    # )

    # from langchain.chains import RetrievalQA
    #
    # qa_chain = RetrievalQA.from_chain_type(
    #     llm=llm,
    #     retriever=vectordb.as_retriever(), chain_type="stuff",
    #     chain_type_kwargs={"prompt": prompt},
    #     return_source_documents=True
    # )

    chain = load_summarize_chain(llm,
                                 chain_type="map_reduce",
                                 map_prompt=chat_prompt_map,
                                 combine_prompt=chat_prompt_combine,
                                 verbose=True
                                 )

    documents = load_and_split_documents(file_name)
    # TODO read about details of how token_max works
    topics_found = chain.run({"input_documents": documents, 'token_max': 2048})
    print(f'Response from LLM: {topics_found}')
    store_text_into_file(f'./llm_results/{file_name}', topics_found)
    # print(f"The final result: " + topics_found['result'])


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
    # testFile = "/Users/dmytro_iermolovych/programming/video_summarization/transcript/youtube/5dYghD5-bXw.txt"
    testFile = "./transcripts/youtube/2qiVDb2s9qE.txt"
    # loadedText = print_text_from_file(testFile)

    # generate_summary_via_staff_chain(testFile)
    generate_summary_via_map_reduce_chain(testFile)

    youtube_video_id = "2qiVDb2s9qE"
    youtube_video_url = f'https://www.youtube.com/watch?v={youtube_video_id}'
    extracted_audio_file = f'downloaded_files/youtube/{youtube_video_id}.mp3'
    extracted_subtitles_file = f'downloaded_files/youtube/{youtube_video_id}.txt'

    transcript_output_file = f'transcripts/youtube/{youtube_video_id}.txt'

    # download_youtube_audio(youtube_video_url, extracted_audio_file)
    # load_transcript(youtube_video_id, extracted_subtitles_file)
    # transcribe_audio(extracted_audio_file, transcript_output_file)
