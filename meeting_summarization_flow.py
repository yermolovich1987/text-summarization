###
#   This file contains the implementation of the final document summarization flow.
###
import os

from langchain_ollama import OllamaLLM
from langchain.globals import set_verbose, set_debug

from langchain_core.prompts import PromptTemplate

from langchain.chains.summarize import load_summarize_chain

import input.arguments
from docload.audio_extractors import extract_audio_from_video_to_file, transcribe_audio
from helpers.file_operations import store_text_into_file
from input.arguments import Config, parse_input_arguments
from prompts import refine

from docload.docloaders import load_and_split_documents_v2

from pathlib import Path

import logging
import sys

from datetime import datetime

import time

from watchdog.events import FileSystemEvent, FileSystemEventHandler, FileCreatedEvent
from watchdog.observers import Observer

###
# Constant definitions below
###
TOKEN_MAX_SIZE = 2048
CHUNK_SIZE = 2048  # 1024

TRANSCRIPT_FOLDER = "./transcripts/"
AUDIO_FOLDER = "./downloaded_files/"
PROCESSED_FILES_DIRECTORY_SUFFIX = "/processed"
FAILED_FILES_DIRECTORY_SUFFIX = "/failed"

logger = logging.getLogger(__name__)


def generate_summary_via_refine_chain_with_model(path_to_file: str, config: Config):
    summarization_start_time = datetime.now()
    file_name_extracted = Path(path_to_file).stem
    logger.info(f"=== Starting summarization of the file {file_name_extracted} at {summarization_start_time}")

    # Definition of LLM provider/tool to use, just redefine it here to swap to other implementation.
    llm = OllamaLLM(model=config.llm_model_name,
                    num_predict=1024,
                    # Temperature is intentionally set to 0 to reduce hallucination and get repetitive results
                    temperature=0,
                    num_ctx=TOKEN_MAX_SIZE)

    # Set verbose modes
    # set_debug(True)
    set_verbose(True)

    if config.is_english_summary():
        question_prompt = refine.REFINE_QUESTION_PROMPT_LLAMA_TEMPLATE_v1
        refine_prompt = refine.REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v4
    else:
        question_prompt = refine.REFINE_QUESTION_PROMPT_LLAMA_TEMPLATE_v1_CZECH
        refine_prompt = refine.REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v4_CZECH

    chain = load_summarize_chain(llm,
                                 chain_type="refine",
                                 return_intermediate_steps=True,
                                 question_prompt=PromptTemplate.from_template(question_prompt),
                                 refine_prompt=PromptTemplate.from_template(refine_prompt),
                                 verbose=True
                                 )

    documents = load_and_split_documents_v2(path_to_file, CHUNK_SIZE, 200)
    llm_response = chain.invoke({"input_documents": documents, 'token_max': TOKEN_MAX_SIZE}, return_only_outputs=True)
    print(f'Response from LLM: {llm_response}')
    store_text_into_file(f'./llm_results/{file_name_extracted}_{time.time_ns()}.txt', llm_response['output_text'])

    summarization_end_time = datetime.now()
    logger.info(f'=== Finished summarization process at : {summarization_end_time}')
    summarization_time_seconds = (summarization_end_time - summarization_start_time).total_seconds()
    logger.info(f"=== The time of execution of summarization process : {summarization_time_seconds:.03f} s")


def execute_once(current_config: Config):
    program_start_time = datetime.now()
    logger.info(f"Started execution of the whole meeting summarization pipeline at {program_start_time}.")
    if not Path(current_config.input_file).is_file():
        raise Exception(f"Directory is passed instead of file {current_config.input_file}")

    file_name = Path(current_config.input_file).stem
    logger.info(f"===   Path to video file that will be processed: {current_config.input_file}")
    logger.info(f"===   Extracted file name to process: {file_name}")
    extracted_meeting_audio_file = f'{AUDIO_FOLDER}{file_name}.mp3'
    logger.info(f"===   Path to extracted file: {extracted_meeting_audio_file}")
    transcript_local_output_file = f"{TRANSCRIPT_FOLDER}{file_name}.txt"
    logger.info(f"===   Path to file with full transcript of meeting: {transcript_local_output_file}")
    if Path(extracted_meeting_audio_file).exists():
        logger.warning("Extracted audio is already existed, so skipping audio extraction process.")
    else:
        logger.info("Start audio extraction process.")
        extract_audio_from_video_to_file(current_config.input_file, extracted_meeting_audio_file)
    if Path(transcript_local_output_file).exists():
        logger.warning("Transcript file for current audio file already exists, so skipping transcript process.")
    else:
        logger.info("Start transcription process with Whisper model.")
        transcribe_audio(extracted_meeting_audio_file, transcript_local_output_file)
    # Start of the process of meeting summarization
    generate_summary_via_refine_chain_with_model(transcript_local_output_file, current_config)
    program_end_time = datetime.now()
    logger.info(f'=== Finished whole summarization pipeline at : {program_end_time}')
    total_program_time_seconds = (program_end_time - program_start_time).total_seconds()
    logger.info(f"=== The time of execution of full summarization pipeline is : {total_program_time_seconds:.03f} s")


class MyEventHandler(FileSystemEventHandler):
    def __init__(self, summary_language, llm_model_name, whisper_model_name):
        self.summary_language = summary_language
        self.llm_model_name = llm_model_name
        self.whisper_model_name = whisper_model_name

    def on_created(self, event: FileCreatedEvent) -> None:
        print(event)
        file_name = Path(event.src_path).stem
        file_directory = Path(event.src_path).parent.name
        print(f"File name {file_name}")
        print(f"File directory {file_directory}")
        success_directory = file_directory + PROCESSED_FILES_DIRECTORY_SUFFIX
        failed_directory = file_directory + FAILED_FILES_DIRECTORY_SUFFIX

        try:
            execute_once(Config(event.src_path, self.summary_language, self.llm_model_name, self.whisper_model_name))
            os.makedirs(success_directory, exist_ok=True)
            os.rename(event.src_path, success_directory + "/" + file_name)
        except Exception:
            logging.exception("Error occurred during file processing, moving it to failed folder")
            os.makedirs(failed_directory, exist_ok=True)
            os.rename(event.src_path, failed_directory + "/" + file_name)


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    argv = sys.argv[1:]
    config: Config = parse_input_arguments(argv)

    if config.is_file_configured():
        execute_once(config)

    if config.is_directory_configured():
        event_handler = MyEventHandler(config.summary_language, config.llm_model_name, config.whisper_model_name)
        observer = Observer()
        observer.schedule(event_handler, config.directory, recursive=False)
        observer.start()
        try:
            while True:
                logger.info("--- Executing loop")
                time.sleep(5)
        finally:
            observer.stop()
            observer.join()
