from time import sleep
from typing import Any, Dict, List, Optional

import requests
from loguru import logger


def get_completion_with_retry(
    message: List[Dict[str, Any]],
    api_params: Dict[str, Any],
    api_endpoint: str,
    api_headers: Dict[str, Any],
    max_retries: int = 5,
) -> Optional[str]:
    """
    Make a single API request with exponential back-off retry logic.
    
    Args:
        message: List of message dictionaries for the API
        api_params: Additional API parameters
        api_endpoint: API endpoint URL
        api_headers: Request headers
        max_retries: Maximum number of retry attempts
        
    Returns:
        Response content string if successful, None if all retries fail
        
    Raises:
        ValueError: If input parameters are invalid
    """
    # Input validation
    if not message or not isinstance(message, list):
        raise ValueError("message must be a non-empty list")
    
    if not api_endpoint or not isinstance(api_endpoint, str):
        raise ValueError("api_endpoint must be a non-empty string")
    
    if not api_headers or not isinstance(api_headers, dict):
        raise ValueError("api_headers must be a non-empty dictionary")
    
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    
    payload = api_params.copy()
    payload["messages"] = message

    for attempt in range(max_retries):
        try:
            response = requests.post(api_endpoint, json=payload, headers=api_headers)
            response.raise_for_status()  # Raises an HTTPError for bad responses
            return response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.Timeout as e:
            logger.warning(f"Timeout on attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)  # Exponential back-off
        except requests.exceptions.ConnectionError as e:
            logger.warning(f"Connection error on attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)
        except requests.exceptions.HTTPError as e:
            logger.warning(f"HTTP error on attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)
        except requests.exceptions.RequestException as e:
            logger.warning(f"Request exception on attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)

    logger.error("All retry attempts failed.")
    return None


def get_embedding_with_retry(
    text: str,
    api_endpoint: str,
    api_headers: Dict[str, Any],
    api_model_name: str,
    max_retries: int = 5,
    # dimension: int = 1024,
) -> Optional[List[float]]:
    """
    Generate text embeddings with retry logic.
    
    Args:
        text: Input text to embed
        api_endpoint: API endpoint URL
        api_headers: Request headers
        api_model_name: Model name for embedding generation
        max_retries: Maximum number of retry attempts
        
    Returns:
        Embedding vector as list of floats if successful, None if all retries fail
        
    Raises:
        ValueError: If input parameters are invalid
    """
    # Input validation
    if not text or not isinstance(text, str):
        raise ValueError("text must be a non-empty string")
    
    if not api_endpoint or not isinstance(api_endpoint, str):
        raise ValueError("api_endpoint must be a non-empty string")
    
    if not api_headers or not isinstance(api_headers, dict):
        raise ValueError("api_headers must be a non-empty dictionary")
    
    if not api_model_name or not isinstance(api_model_name, str):
        raise ValueError("api_model_name must be a non-empty string")
    
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    
    payload = {
        "input": text,
        "model": api_model_name,
        # "dimensions": dimension,
    }
    for attempt in range(max_retries):
        try:
            response = requests.post(api_endpoint, json=payload, headers=api_headers)
            response.raise_for_status()
            data = response.json()
            if (
                "data" in data
                and len(data["data"]) > 0
                and "embedding" in data["data"][0]
            ):
                return data["data"][0]["embedding"]
            else:
                logger.warning(f"Invalid embedding response: {data}")
                return None
        except requests.exceptions.Timeout as e:
            logger.warning(f"Timeout on embedding attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)
        except requests.exceptions.ConnectionError as e:
            logger.warning(f"Connection error on embedding attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)
        except requests.exceptions.HTTPError as e:
            logger.warning(f"HTTP error on embedding attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)
        except requests.exceptions.RequestException as e:
            logger.warning(f"Request exception on embedding attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)
        except (KeyError, ValueError) as e:
            logger.warning(f"Data parsing error on embedding attempt {attempt + 1}: {str(e)}")
            sleep(2**attempt)
    logger.error("All retry attempts for embedding failed.")
    return None
