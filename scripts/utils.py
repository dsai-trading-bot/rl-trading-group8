import importlib.util
import os
from pathlib import Path
from typing import Dict, Union

import pandas as pd


def load_config(path: str):
    """
    Dynamically loads a Python configuration file as a module.

    This function leverages `importlib` to treat a .py file at a specific 
    path as a module, allowing the program to access its variables (e.g., 
    SYMBOLS, DATA_PARAMS) programmatically.

    Parameters:
    path : str
        The file system path to the .py configuration file.

    Returns:

    module
        A module object containing the variables and attributes defined 
        within the specified configuration file.
    """
    # Create a module specification from the file location
    spec = importlib.util.spec_from_file_location("config", path)
    
    # Create a new module based on that specification
    config = importlib.util.module_from_spec(spec)
    
    # Execute the module code in its own namespace to populate its attributes
    spec.loader.exec_module(config)
    
    return config


def _load_from_dir(save_dir: Union[str, Path]) -> Dict[str, pd.DataFrame]: 
    """
    Loads all CSV dataframes from a specified directory into a dictionary.

    The function expects files to be named using the convention:
    'SYMBOL_startdate_enddate.csv'. It extracts the symbol from the filename 
    and uses it as the dictionary key.

    Parameters:

    save_dir : Union[str, Path]
        The directory path containing the CSV files to be loaded.

    Returns:

    Dict[str, pd.DataFrame]
        A dictionary where keys are stock symbols (str) and values are 
        the loaded pandas DataFrames.

    Raises:

    AssertionError
        If a file does not follow the 'SYMBOL_startdate_enddate.csv' format 
        or if no CSV files are found in the directory.
    """
    dataframes = {}
    
    # Iterate through a sorted list of files in the directory
    for file in sorted(os.listdir(save_dir)):
        file_path = os.path.join(save_dir, file)
        
        # Process only files ending with .csv
        if os.path.isfile(file_path) and file_path.endswith(".csv"):
            # Load the CSV, using the first column as the index
            df = pd.read_csv(file_path, index_col=0)
            
            # Extract metadata from the filename
            # Expected format: SYMBOL_startdate_enddate.csv
            splits = file.split("_")
            
            # Validation: Filename must have exactly three parts separated by underscores
            assert len(splits) == 3, f"Tried to load unexpected file {file_path}"
            
            # Assign the dataframe to the symbol key (the first part of the split)
            symbol = splits[0]
            dataframes[symbol] = df
            
    # Final check to ensure at least one dataframe was retrieved
    assert len(dataframes) > 0, f"Couldn't find any csv files in {save_dir}."
    
    return dataframes