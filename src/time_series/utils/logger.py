import csv
import os

def _create_folder(path): 
        os.makedirs(os.path.dirname(path), exist_ok=True)
def _log(path, value_dict: dict) -> None:
    _create_folder(path)

    file_exists = os.path.isfile(path)

    with open(path, mode="a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=value_dict.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(value_dict)


def log_generic(path, **kwargs): 
    _log(path, kwargs)