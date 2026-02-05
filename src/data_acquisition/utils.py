from dotenv import load_dotenv
import os 

def get_api_keys(data_type : str = "finance") -> dict[str, str]:
    """
    Getter method to provide API keys from the .env file. 

    Parameters
    ----------
    data_type : str
        Data type to get the API keys for. 
        Valid options: ["finance", "news"]

    Returns
    -------
    dict[str]
        Dictionary containing the API keys.
    """
    load_dotenv()
    if data_type == "finance":
        return {
            "API_KEY": os.getenv("APCA_API_KEY_ID"),
            "SECRET_KEY": os.getenv("APCA_API_SECRET_KEY")
        }
    elif data_type == "news":
        return  {
            "NEWSAPI_ORG_KEY": os.getenv("NEWSAPI_ORG_KEY")
        }
    else: 
        raise ValueError(f"Data type {data_type} not implemented yet.")
    

if __name__ == "__main__":
    print(get_api_keys())