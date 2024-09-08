# text-summarization
## Overview
This program represent the research for meeting summarization process using LLMs.

## External dependencies
### Python version required - ```3.11```
### External Ollama LLM tool needed for running local LLM instance. 
OLlama can be installed from their site for different OS - ```https://ollama.com/download/linux```
After installation run the next command to run required Llama3.1 model locally:
```shell
ollama run llama3.1
```
### Other packages installation
To install all other required dependencies version run:
```shell
pip install -r requirements.txt
```

## Dependencies management
To freeze dependencies versions in requirements.txt =>
```shell 
pip freeze > requirements.txt
```

## Running program
To run the final version of the program execute the next command in the root folder:
```shell
python meeting_summarization_flow.py -i {path_to_file_with_meeting_recording}
```

Other optional arguments that can b passed to the program:
```
-l => specify the language of the generated summary, can be either 'cz' for Czech Language or 'en' for English. Default to Czech.
-m => LLM model name to use (should be the name supported by Ollama). Default to llama3.1.
-w => Whisper model to use (should be the name supported by Whisper). Default to large.
-d => specify the directory to track new files in; can be used with or without -i flag.
```

## Additional notes
* Current version of program stores the intermediate steps results on the disc in the next folders (which are not cleaned up automatically)
  * downloaded_files - video files extracted from audio in the mp3 format.
  * transcripts - the file with full audio to text transcription.
  * llm_results - the text file with output summary named according to the input file name + timestamp.
* Folder ```rejected_flows``` contains different script versions for different implementation
options that was rejected during research. Left them for history purposes and as
a source of useful future ideas.