import os
import moviepy.editor as mp

import whisper

# using time module
from datetime import datetime

from helpers.file_operations import store_text_into_file

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def extract_audio_from_video_to_file(input_media_file: str, output_audio_file: str):
    # Create directory if not exists.
    os.makedirs(os.path.dirname(output_audio_file), exist_ok=True)
    # Load the video
    try:
        media = mp.VideoFileClip(input_media_file)
    except KeyError:
        media = mp.AudioFileClip(input_media_file)
    # Extract the audio from the video, or simply convert audio to expected format
    audio_file = media.audio
    audio_file.write_audiofile(filename=output_audio_file, verbose=True)


def transcribe_audio(path_to_audio, path_to_output_file, whisper_model_name):
    start_time = datetime.now()
    logger.info(f'### Start time of video transcription: {start_time}')

    model = whisper.load_model(whisper_model_name, device="cpu")
    options = {"task": "transcribe", "fp16": False, 'no_speech_threshold': 0.1,
               "condition_on_previous_text": False, "logprob_threshold": -1.00, "without_timestamps": True}
    result = model.transcribe(path_to_audio, verbose=True, language='czech', **options)

    end_time = datetime.now()
    logger.info(f'### End time of video transcription: {end_time}')
    # find difference loop start and end time and display
    td = (end_time - start_time).total_seconds()
    logger.info(f"The total time of video transcription process is : {td:.03f} s")
    store_text_into_file(path_to_output_file, result["text"])
