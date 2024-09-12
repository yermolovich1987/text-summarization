# Press the green button in the gutter to run the script.
from translate.translate_meeting import translate_with_llm

if __name__ == '__main__':
    # translate_with_llm("transcripts/local/nux_2024-07-11T13_26_13.072Z.txt")
    # translate_with_llm("transcripts/local/nux_2024-07-15T09_03_27.258Z (pondělní status).txt")
    # translate_with_llm("transcripts/local/nux_2024-07-15T09_29_07.435Z (pondělní status).txt")
    translate_with_llm("../transcripts/latest/nux_2024-07-24T09_20_52.215Z (Filament).txt")
