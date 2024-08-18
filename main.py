# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings.sentence_transformer import (
    SentenceTransformerEmbeddings
)

from langchain_community.vectorstores import Chroma

from langchain_community.llms import GPT4All
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.globals import set_verbose, set_debug

from langchain_core.prompts import PromptTemplate

from langchain.chains.summarize import load_summarize_chain

import chromadb
from chromadb.config import Settings

import os

from pytube import YouTube
import moviepy.editor as mp

from youtube_transcript_api import YouTubeTranscriptApi

# using time module
import time

# Use a pipeline as a high-level helper
from transformers import pipeline
from huggingface_hub import login

from helpers.file_operations import store_text_into_file
from prompts.initial import INITIAL_MAP_PROMPT_TEMPLATE, INITIAL_REDUCE_PROMPT_TEMPLATE, MAP_PROMPT_TEMPLATE_v1, \
    REDUCE_PROMPT_TEMPLATE_v1, OOTB_PROMPT, OOTB_PROMPT_TRANSLATE, REFINE_QUESTION_PROMPT_INITIAL_TEMPLATE, \
    REFINE_REFINE_PROMPT_INITIAL_TEMPLATE, REFINE_QUESTION_PROMPT_NEW_15_08, REFINE_REFINE_PROMPT_NEW_15_08
from docload.docloaders import load_and_split_documents_v1, load_and_split_documents_v2
from docload.audio_extractors import extract_audio_from_video_to_file, transcribe_audio
from translate.translate_meeting import translate_with_llm

TOKEN_MAX_SIZE = 2048
CHUNK_SIZE = 1024
TARGET_LENGTH = 1000

LLAMA_3_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_WIDE_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct-128k-Q4_0.gguf"
AYA_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/aya-23-8B-f16.gguf"
GPT_FALCON_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/gpt4all-falcon-newbpe-q4_0.gguf"
ROOT_FOLDER_FOR_MEETING_RECORDINGS = "/Users/dmytro_iermolovych/programming/meeting_summarization/summarization/"


def print_text_from_file(file_name):
    file = open(file_name, "r")
    text = file.read()
    file.close()

    # Use a breakpoint in the code line below to debug your script.
    print(f'Loaded text from file, {text}')
    return text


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
        model=LLAMA_3_MODEL,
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


# def generate_summary_via_map_reduce_chain(path_to_file: str):
#     file_name = os.path.basename(path_to_file).split('/')[-1]
#     print(f'Extracted file name {file_name}')
#
#     llm = GPT4All(
#         model=LLAMA_3_MODEL,
#         verbose=True,
#         max_tokens=10000,
#         backend="gptj",
#         device="gpu",
#         n_threads=8)
#
#     # Set verbose modes
#     set_debug(True)
#     set_verbose(True)
#
#     chain = load_summarize_chain(llm,
#                                  chain_type="map_reduce",
#                                  map_prompt=PromptTemplate(template=OOTB_PROMPT, input_variables=["text"]),
#                                  combine_prompt=PromptTemplate(template=OOTB_PROMPT_TRANSLATE,
#                                                                input_variables=["text"]),
#                                  verbose=True,
#                                  token_max=5000
#                                  )
#
#     documents = load_and_split_documents_v2(path_to_file, 1024)
#     # TODO read about details of how token_max works
#     topics_found = chain.run({"input_documents": documents, 'token_max': 2048})
#     print(f'Response from LLM: {topics_found}')
#     store_text_into_file(f'./llm_results/{file_name}_{time.time_ns()}', topics_found)


def generate_summary_via_map_reduce_chain_with_model(path_to_file: str, path_to_local_model: str):
    file_name = os.path.basename(path_to_file).split('/')[-1]
    print(f'Extracted file name {file_name}')

    llm = GPT4All(
        model=path_to_local_model,
        verbose=True,
        max_tokens=TOKEN_MAX_SIZE,
        backend="gptj",
        device="gpu",
        n_threads=1,
        temp=0.1)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

    chain = load_summarize_chain(llm,
                                 chain_type="map_reduce",
                                 map_prompt=PromptTemplate(template=OOTB_PROMPT, input_variables=["text"]),
                                 combine_prompt=PromptTemplate(template=OOTB_PROMPT_TRANSLATE,
                                                               input_variables=["text"]),
                                 verbose=True,
                                 token_max=TOKEN_MAX_SIZE
                                 )

    documents = load_and_split_documents_v2(path_to_file, CHUNK_SIZE, 100)
    # TODO read about details of how token_max works
    topics_found = chain.run({"input_documents": documents, 'token_max': TOKEN_MAX_SIZE})
    # topics_found = chain.run({"input_documents": documents})
    print(f'Response from LLM: {topics_found}')
    store_text_into_file(f'./llm_results/{file_name}_{time.time_ns()}', topics_found)


def generate_summary_via_refine_chain_with_model(path_to_file: str, path_to_local_model: str):
    file_name = os.path.basename(path_to_file).split('/')[-1]
    print(f'Extracted file name {file_name}')

    llm = GPT4All(
        model=path_to_local_model,
        verbose=True,
        max_tokens=TOKEN_MAX_SIZE,
        backend="gptj",
        device="gpu",
        n_threads=5,
        # temperature
        temp=0.1)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

#     prompt_template = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
# {{ Act as a professional technical meeting minutes writer but do not add anything from yourself. Tone: official. Format: Technical meeting summary. Length: 300-400 words max. Tasks:highlight action items and owners; highlight the agreements; write short summary if needed; Use bullet points if needed. }}<|eot_id|>
# <|start_header_id|>user<|end_header_id|>{{ Summarize the next part: {text} }}<|eot_id|>"""
#     PROMPT = PromptTemplate(template=REFINE_QUESTION_PROMPT_INITIAL_TEMPLATE, input_variables=["text"])
#     refine_template = (
#             """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
#             {{ Act as a professional technical meeting minutes summarizer but do not add anything from yourself. Tone: official. Your job is to produce a final summary from the text that yout have received and previous summary (you have an opportunity to improve it).}}<|eot_id|>
#             <|start_header_id|>user<|end_header_id|>{{
#             Summarize the next part: {text}
#             Existing summary up to a certain point: {existing_answer}"""
#             + (
#                 f"Given the new context, refine the original summary in English within {TARGET_LENGTH} words: following the format"
#                 "Participants: <participants>"
#                 "Discussed: <Discussed-items>"
#                 "Follow-up actions: <a-list-of-follow-up-actions-with-owner-names>"
#                 "If the context isn't useful, return the original summary. Highlight agreements and follow-up actions and owners."
#                 "}}<|eot_id|>"
#             )
#     )
#     refine_prompt = PromptTemplate(
#         input_variables=["existing_answer", "text"],
#         template=REFINE_REFINE_PROMPT_INITIAL_TEMPLATE,
#     )

    chain = load_summarize_chain(llm,
                                 chain_type="refine",
                                 return_intermediate_steps=False,
                                 question_prompt=PromptTemplate.from_template(REFINE_QUESTION_PROMPT_INITIAL_TEMPLATE),
                                 refine_prompt=PromptTemplate.from_template(REFINE_REFINE_PROMPT_INITIAL_TEMPLATE),
                                 verbose=True
                                 )

    documents = load_and_split_documents_v2(path_to_file, CHUNK_SIZE, 100)
    # TODO read about details of how token_max works
    llm_response = chain({"input_documents": documents, 'token_max': TOKEN_MAX_SIZE}, return_only_outputs=True)
    # topics_found = chain.run({"input_documents": documents})
    print(f'Response from LLM: {llm_response}')
    store_text_into_file(f'./llm_results/{file_name}_{time.time_ns()}', llm_response['output_text'])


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


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    # testFile = "/Users/dmytro_iermolovych/programming/video_summarization/transcript/youtube/5dYghD5-bXw.txt"
    testFile = "./transcripts/youtube/2qiVDb2s9qE.txt"
    # loadedText = print_text_from_file(testFile)

    # generate_summary_via_staff_chain(testFile)
    # generate_summary_via_map_reduce_chain(testFile)
    # generate_summary_via_map_transformers(testFile)
    # generate_summary_via_map_reduce_chain_with_model(testFile, LLAMA_3_1_WIDE_MODEL)

    youtube_video_id = "2qiVDb2s9qE"
    youtube_video_url = f'https://www.youtube.com/watch?v={youtube_video_id}'
    extracted_audio_file = f'downloaded_files/youtube/{youtube_video_id}.mp3'
    extracted_subtitles_file = f'downloaded_files/youtube/{youtube_video_id}.txt'

    transcript_output_file = f'transcripts/youtube/{youtube_video_id}.txt'

    # download_youtube_audio(youtube_video_url, extracted_audio_file)
    # load_transcript(youtube_video_id, extracted_subtitles_file)
    # transcribe_audio(extracted_audio_file, transcript_output_file)

    ### === Experiments with custom meetings
    # test_meeting_name = "delicode_2024-07-17T10_42_58.125Z (schůzka Deli)"
    test_meeting_name = "nux_2024-07-22T08_59_40.603Z_(Investika status)"
    test_meeting_recording = ROOT_FOLDER_FOR_MEETING_RECORDINGS + test_meeting_name + ".webm"
    extracted_meeting_file = f'downloaded_files/local/{test_meeting_name}.mp3'
    transcript_local_output_file = f'transcripts/local/{test_meeting_name}.txt'

    # extract_audio_from_video_to_file(test_meeting_recording, extracted_meeting_file)
    # transcribe_audio(extracted_meeting_file, transcript_local_output_file)
    generate_summary_via_map_reduce_chain_with_model(transcript_local_output_file, LLAMA_3_1_WIDE_MODEL)
    # generate_summary_via_refine_chain_with_model(transcript_local_output_file, LLAMA_3_1_WIDE_MODEL)

    # ### === Experiments with transcript translation with LLMs.
    # translate_with_llm()
