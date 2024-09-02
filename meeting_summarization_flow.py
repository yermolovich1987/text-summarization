###
#   This file contains the implementation of the final document summarization flow.
###
from langchain_ollama import OllamaLLM
from langchain.globals import set_verbose, set_debug

from langchain_core.prompts import PromptTemplate

from langchain.chains.summarize import load_summarize_chain

# using time module
import time

from docload.audio_extractors import extract_audio_from_video_to_file, transcribe_audio
from helpers.file_operations import store_text_into_file
from prompts import refine

from docload.docloaders import load_and_split_documents_v2

from pathlib import Path

import logging
import sys, getopt

from datetime import datetime

EXPECTED_RUN_FORMAT = 'test.py -i <inputfile> -l <language_of_summary(en or cz, default to cz)>'

###
# Constant definitions below
###
TOKEN_MAX_SIZE = 2048
CHUNK_SIZE = 2048  # 1024

MODEL_NAME = "llama3.1"
LLAMA_3_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_WIDE_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct-128k-Q4_0.gguf"
AYA_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/aya-23-8B-f16.gguf"
GPT_FALCON_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/gpt4all-falcon-newbpe-q4_0.gguf"

# ROOT_FOLDER_FOR_MEETING_RECORDINGS = "/Users/dmytro_iermolovych/programming/meeting_summarization/summarization/"
# "/Users/dmytro_iermolovych/programming/meeting_summarization/summarization/nux_2024-07-11T13_26_13.072Z.webm"
# path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-22T08_59_40.603Z_(Investika status).webm"
# path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-11T13_26_13.072Z.webm"
# path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-15T09_03_27.258Z (pondělní status).webm"
# path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-15T09_29_07.435Z (pondělní status).webm"
# path_to_video_file = ROOT_FOLDER_FOR_MEETING_RECORDINGS + "nux_2024-07-24T09_20_52.215Z (Filament).webm"

TRANSCRIPT_FOLDER = "./transcripts/"
AUDIO_FOLDER = "./downloaded_files/"

LANGUAGE_CZ = 'cz'
LANGUAGE_EN = 'en'

logger = logging.getLogger(__name__)


def generate_summary_via_refine_chain_with_model(path_to_file: str, model_name: str):
    summarization_start_time = datetime.now()
    file_name_extracted = Path(path_to_file).stem
    logger.info(f"=== Starting summarization of the file {file_name_extracted} at {summarization_start_time}")

    # Definition of LLM provider/tool to use, just redefine it here to swap to other implementation.
    llm = OllamaLLM(model=model_name,
                    num_gpu=1,
                    num_predict=1024,
                    # Temperature is intentionally set to 0 to reduce hallucination and get repetitive results
                    temperature=0,
                    num_ctx=TOKEN_MAX_SIZE)

    # Set verbose modes
    # set_debug(True)
    set_verbose(True)

    chain = load_summarize_chain(llm,
                                 chain_type="refine",
                                 return_intermediate_steps=True,
                                 question_prompt=PromptTemplate.from_template(
                                     refine.REFINE_QUESTION_PROMPT_LLAMA_TEMPLATE_v1),
                                 refine_prompt=PromptTemplate.from_template(
                                     refine.REFINE_REFINE_PROMPT_LLAMA_TEMPLATE_v4_CZECH),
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


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    input_file = ''
    language = ''
    argv = sys.argv[1:]
    try:
        opts, args = getopt.getopt(argv, "hi:l:", ["ifile=", "lang="])
    except getopt.GetoptError:
        print(EXPECTED_RUN_FORMAT)
        sys.exit(2)
    for opt, arg in opts:
        if opt == '-h':
            print(EXPECTED_RUN_FORMAT)
            sys.exit()
        elif opt in ("-i", "--ifile"):
            input_file = arg
        elif opt in ("-l", "--lang"):
            language = arg

    if not input_file:
        logger.error("Input filename is required. The program run syntax: %s", EXPECTED_RUN_FORMAT)
        sys.exit(2)
    else:
        logger.info('Input file is %s', input_file)

    if not language:
        logger.warning("Language is not specified, fallback to Czech")
        language = LANGUAGE_CZ
    logger.info('Language of summary is %s', language)

    program_start_time = datetime.now()
    logger.info(f"Started execution of the whole meeting summarization pipeline at {program_start_time}.")

    file_name = Path(input_file).stem
    logger.info(f"===   Path to video file that will be processed: {input_file}")
    logger.info(f"===   Extracted file name to process: {file_name}")

    extracted_meeting_audio_file = f'{AUDIO_FOLDER}{file_name}.mp3'
    logger.info(f"===   Path to extracted file: {extracted_meeting_audio_file}")

    transcript_local_output_file = f"{TRANSCRIPT_FOLDER}{file_name}.txt"
    logger.info(f"===   Path to file with full transcript of meeting: {transcript_local_output_file}")

    if Path(extracted_meeting_audio_file).exists():
        logger.warning("Extracted audio is already existed, so skipping audio extraction process.")
    else:
        logger.info("Start audio extraction process.")
        extract_audio_from_video_to_file(input_file, extracted_meeting_audio_file)

    if Path(transcript_local_output_file).exists():
        logger.warning("Transcript file for current audio file already exists, so skipping transcript process.")
    else:
        logger.info("Start transcription process with Whisper model.")
        transcribe_audio(extracted_meeting_audio_file, transcript_local_output_file)

    # Start of the process of meeting summarization
    generate_summary_via_refine_chain_with_model(transcript_local_output_file, MODEL_NAME)

    program_end_time = datetime.now()
    logger.info(f'=== Finished whole summarization pipeline at : {program_end_time}')
    total_program_time_seconds = (program_end_time - program_start_time).total_seconds()
    logger.info(f"=== The time of execution of full summarization pipeline is : {total_program_time_seconds:.03f} s")
