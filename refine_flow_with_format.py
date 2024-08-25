# This is a sample Python script.
from langchain.chains.structured_output import create_structured_output_runnable
# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

from langchain_community.llms import GPT4All
from langchain.globals import set_verbose, set_debug

from langchain_core.prompts import PromptTemplate

from langchain.chains.summarize import load_summarize_chain
from langchain.chains import create_structured_output_runnable
import os

# using time module
import time

# Use a pipeline as a high-level helper
from transformers import pipeline
from huggingface_hub import login

from docload.audio_extractors import extract_audio_from_video_to_file, transcribe_audio
from helpers.file_operations import store_text_into_file
from prompts import refine

from docload.docloaders import load_and_split_documents_v2

from pathlib import Path

from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field, validator

TOKEN_MAX_SIZE = 2048
CHUNK_SIZE = 700  # 2000  # 1024

LLAMA_3_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_WIDE_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct-128k-Q4_0.gguf"
AYA_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/aya-23-8B-f16.gguf"
GPT_FALCON_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/gpt4all-falcon-newbpe-q4_0.gguf"

ROOT_FOLDER_FOR_MEETING_RECORDINGS = "/Users/dmytro_iermolovych/programming/meeting_summarization/summarization/"
TRANSCRIPT_FOLDER = "transcripts/local/"
AUDIO_FOLDER = "downloaded_files/local/"


# Define your desired data structure.
class Summary(BaseModel):
    meeting_overview: str = Field(description="Overview of the main points discussed on meeting and its purpose")
    subject_discussed: list[str] = Field(description="List of discussed items")
    agreements: list[str] = Field(description="List of agreements achieved on meeting")
    follow_up_actions: list[str] = Field(description="List of follow up actions")

    # You can add custom validation logic easily with Pydantic.
    # @validator("setup")
    # def question_ends_with_question_mark(cls, field):
    #     if field[-1] != "?":
    #         raise ValueError("Badly formed question!")
    #     return field


def print_text_from_file(file_name):
    file = open(file_name, "r")
    text = file.read()
    file.close()

    # Use a breakpoint in the code line below to debug your script.
    print(f'Loaded text from file, {text}')
    return text


def generate_summary_via_refine_chain_with_model(path_to_file: str, path_to_local_model: str):
    file_name_extracted = Path(path_to_video_file).stem
    print(f'Extracted file name {file_name_extracted}')

    llm = GPT4All(
        model=path_to_local_model,
        verbose=True,
        max_tokens=TOKEN_MAX_SIZE,
        # backend="gptj",
        device="gpu",
        n_threads=1,
        n_predict=700,  # default is 254
        # temperature
        temp=0)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

    output_parser = PydanticOutputParser(pydantic_object=Summary)
    format_instructions = output_parser.get_format_instructions()

    # create_structured_output_runnable()
    initial_system_message = '''You are a world-class assistant for summarizing technical meetings in a structured JSON format.
-----
Text to summarize: {text}    
----- 
Format instructions: {format_instructions}
'''
    refine_message_template = '''You are a world-class assistant for refining summaries in a structured JSON format. Combine 
the existed summary up to this point with new transcript part into a single JSON document. Take new information just if
it make sense and does not duplicate existed.
-----
Existing summary: {existing_answer}
-----------------
New meeting transcript part: {text}
-----------------
Format instructions: {format_instructions}

'''

    chain = load_summarize_chain(llm,
                                 chain_type="refine",
                                 return_intermediate_steps=True,
                                 question_prompt=PromptTemplate.from_template(initial_system_message,
                                                                              partial_variables={
                                                                                  "format_instructions": format_instructions}),
                                 refine_prompt=
                                 PromptTemplate.from_template(refine_message_template,
                                                              partial_variables={
                                                                  "format_instructions": format_instructions}),
                                 verbose=True
                                 )

    # chain.with_st

    documents = load_and_split_documents_v2(path_to_file, CHUNK_SIZE, 200)
    llm_response = chain({"input_documents": documents, 'token_max': TOKEN_MAX_SIZE}, return_only_outputs=True)
    # topics_found = chain.run({"input_documents": documents})
    print(f'Response from LLM: {llm_response}')
    store_text_into_file(f'./llm_results/{file_name_extracted}_{time.time_ns()}.txt', llm_response['output_text'])


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

    # path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-22T08_59_40.603Z_(Investika status).webm"
    path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-11T13_26_13.072Z.webm"
    # path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-15T09_03_27.258Z (pondělní status).webm"
    # path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-15T09_29_07.435Z (pondělní status).webm"
    # path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-24T09_20_52.215Z (Filament).webm"
    file_name = Path(path_to_video_file).stem

    print(f"===   Path to original video file: {path_to_video_file}")
    print(f"===   File name to process: {file_name}")

    extracted_meeting_audio_file = f'{AUDIO_FOLDER}{file_name}.mp3'

    print(f"===   Path to audio file: {extracted_meeting_audio_file}")

    transcript_local_output_file = f"{TRANSCRIPT_FOLDER}{file_name}.txt"

    print(f"===   Path to transcript file: {transcript_local_output_file}")

    if Path(extracted_meeting_audio_file).exists():
        print("!!!   Extracted audio is already existed, so skipping audio extraction process.")
    else:
        print("Start audio extraction process.")
        extract_audio_from_video_to_file(path_to_video_file, extracted_meeting_audio_file)

    if Path(transcript_local_output_file).exists():
        print("!!!   Transcript file for current audio file already exists, so skipping transcript process.")
    else:
        print("Start transcription process with Whisper model.")
        transcribe_audio(extracted_meeting_audio_file, transcript_local_output_file)

    ### === Experiments with custom meetings

    generate_summary_via_refine_chain_with_model(transcript_local_output_file, LLAMA_3_1_WIDE_MODEL)
