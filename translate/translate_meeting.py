from langchain_community.llms import GPT4All
from langchain.globals import set_verbose, set_debug
from langchain_core.prompts import PromptTemplate

from docload.docloaders import load_and_split_documents_v2

from pathlib import Path
import os

PROMPT_TEMPLATE_V1 = """Translate the next text from Czech to English. Return just translated text in English, no need for additional system or other information from you: 
''' {text} '''
"""

PROMPT_TEMPLATE_V2 = """Translate the next text from Czech to English. 
Do the translation process in the next steps:
* Translate text.
* Check that response contains only translated text in English (there should be no Czech words, notes from the model or special EOS tags).
* Check that translated text is close to the original text.
* If anything fails, regenerate response and do the same procedure one more time.
    
Text to translate is below in the single quotes:
\"{text}\""""

LLAMA_3_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct.Q4_0.gguf"
LLAMA_3_1_WIDE_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/Meta-Llama-3.1-8B-Instruct-128k-Q4_0.gguf"
AYA_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/aya-23-8B-f16.gguf"
GPT_FALCON_MODEL = "/Users/dmytro_iermolovych/Library/Application Support/nomic.ai/GPT4All/gpt4all-falcon-newbpe-q4_0.gguf"

TRANSLATED_TEXT_DIRECTORY = "translated_texts/local/"


def translate_with_llm():
    # test_meeting_name = "delicode_2024-07-17T10_42_58.125Z (schůzka Deli)"
    test_meeting_name = "nux_2024-07-22T08_59_40.603Z_(Investika status)"
    file_to_process = f'transcripts/local/{test_meeting_name}.txt'
    output_translate_file = f'translated_texts/local/{test_meeting_name}.txt'

    llm = GPT4All(
        model=AYA_MODEL,
        verbose=True,
        max_tokens=2048,
        backend="gptj",
        device="gpu",
        temp=0.1,
        n_threads=1)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

    documents = load_and_split_documents_v2(file_to_process, 2000, 200)

    translation_prompt_template = PROMPT_TEMPLATE_V1
    translate_prompt = PromptTemplate.from_template(translation_prompt_template)

    with open(output_translate_file, 'a') as f:
        for document in documents:
            chain = (
                    translate_prompt | llm
            )
            response = chain.invoke({"text": document.page_content})
            print("========  Translated part")
            print(response)
            print("========")

            f.write("========  Translated part")
            f.write("\n")
            f.write(response)
            f.write("\n")
            f.write("========")
            f.write("\n")


def translate_with_llm(text_file_to_translate: str):
    file_name = Path(text_file_to_translate).stem
    output_translate_file = f'{TRANSLATED_TEXT_DIRECTORY}{file_name}.txt'

    llm = GPT4All(
        model=AYA_MODEL,
        verbose=True,
        max_tokens=2048,
        backend="gptj",
        device="gpu",
        temp=0.1,
        n_threads=1)

    # Set verbose modes
    set_debug(True)
    set_verbose(True)

    documents = load_and_split_documents_v2(text_file_to_translate, 2000, 200)

    translation_prompt_template = PROMPT_TEMPLATE_V1
    translate_prompt = PromptTemplate.from_template(translation_prompt_template)

    # delete file if exists
    if os.path.exists(output_translate_file):
        os.remove(output_translate_file)

    with open(output_translate_file, 'a') as f:
        for document in documents:
            chain = (
                    translate_prompt | llm
            )
            response = chain.invoke({"text": document.page_content})
            print("========  Translated part")
            print(response)
            print("========")

            f.write("========  Translated part")
            f.write("\n")
            f.write(response)
            f.write("\n")
            f.write("========")
            f.write("\n")
