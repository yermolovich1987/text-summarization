import sys, getopt
import logging

LANGUAGE_CZ = 'cz'
LANGUAGE_EN = 'en'

DEFAULT_LLM_MODEL_NAME = "llama3.1"
DEFAULT_WHISPER_MODEL_NAME = "large"

SUPPORTED_LANGUAGES = [LANGUAGE_CZ, LANGUAGE_EN]
EXPECTED_RUN_FORMAT = 'meeting_summarization_flow.py -i <inputfile> -l <language_of_summary(en or cz, default to cz)>'

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class Config:
    def __init__(self, input_file, summary_language, llm_model_name, whisper_model_name, directory=''):
        self.input_file = input_file
        self.summary_language = summary_language
        self.llm_model_name = llm_model_name
        self.whisper_model_name = whisper_model_name
        self.directory = directory

    def is_english_summary(self):
        return self.summary_language == LANGUAGE_EN

    def is_directory_configured(self):
        return len(self.directory) > 0

    def is_file_configured(self):
        return len(self.input_file) > 0


def parse_input_arguments(arguments: list[str]) -> Config:
    input_file = ''
    language = ''
    llm_model = ''
    whisper_model = ''
    directory = ''

    try:
        opts, args = getopt.getopt(arguments, "hi:l:m:w:d:",
                                   ["ifile=", "lang=", "llm_model=", "whisper_model=", "directory="])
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
        elif opt in ("-m", "--llm_model"):
            llm_model = arg
        elif opt in ("-w", "--whisper_model"):
            whisper_model = arg
        elif opt in ("-d", "--directory"):
            directory = arg

    if not input_file and not directory:
        logger.error("Input filename or directory is required. The program run syntax: %s", EXPECTED_RUN_FORMAT)
        sys.exit(2)
    else:
        logger.info('Input file is %s', input_file)

    if not language:
        logger.warning("Language is not specified, fallback to Czech")
        language = LANGUAGE_CZ
    if language not in SUPPORTED_LANGUAGES:
        logger.error(f"Unsupported language {language}, expected languages: {SUPPORTED_LANGUAGES}")
        sys.exit(2)
    logger.info('Language of summary is %s', language)

    if not llm_model:
        logger.warning(f"LLM model is not specified, fallback to default {DEFAULT_LLM_MODEL_NAME}")
        llm_model = DEFAULT_LLM_MODEL_NAME
    logger.info('LLM model is %s', llm_model)

    if not whisper_model:
        logger.warning(f"Whisper model is not specified, fallback to default {DEFAULT_WHISPER_MODEL_NAME}")
        whisper_model = DEFAULT_WHISPER_MODEL_NAME
    logger.info('Whisper model is %s', whisper_model)

    if directory:
        logger.info(f"Configured directory to track {directory}")
        return Config(input_file, language, llm_model, whisper_model, directory)
    else:
        return Config(input_file, language, llm_model, whisper_model)
