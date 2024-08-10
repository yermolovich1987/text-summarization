def store_text_into_file(path_to_output_file, result):
    file = open(path_to_output_file, "w")
    file.write(result)
    file.close()
