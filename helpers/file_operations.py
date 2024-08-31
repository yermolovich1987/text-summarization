def store_text_into_file(path_to_output_file, result):
    print(f'!!!   Storing data of length {len(result)} into file {path_to_output_file}')
    file = open(path_to_output_file, "w")
    file.write(result)
    file.close()
