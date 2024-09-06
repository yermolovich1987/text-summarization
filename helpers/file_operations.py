import os


def store_text_into_file(path_to_output_file, result):
    print(f'!!!   Storing data of length {len(result)} into file {path_to_output_file}')
    os.makedirs(os.path.dirname(path_to_output_file), exist_ok=True)
    file = open(path_to_output_file, "w")
    file.write(result)
    file.close()
