import requests
from transformers import AutoTokenizer

MODEL_ID = "LiquidAI/LFM2.5-1.2B-Instruct-MLX-bf16"
API_URL = "http://localhost:8080/v1/chat/completions"

_tokenizer = None


def get_tokenizer():
    """Load and cache the tokenizer (does NOT load the full model)."""
    global _tokenizer
    if _tokenizer is None:
        print(f"Loading tokenizer: {MODEL_ID}")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    return _tokenizer


def count_tokens(text: str) -> int:
    """Count tokens in a string using the tokenizer."""
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text))


def generate_text(
    messages: list[dict],
    max_tokens: int = 512,
    temp: float = 0.1,
    top_p: float = 0.1,
    top_k: int = 50,
    repetition_penalty: float = 1.05,
) -> str:
    """Generate text from a list of chat messages via MLX LM server API."""
    # Prepare the API request
    payload = {
        "messages": messages,
        "temperature": temp,
        "top_k": top_k,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "max_tokens": max_tokens
    }

    try:
        # Make the API call
        response = requests.post(API_URL, headers={"Content-Type": "application/json"}, json=payload)
        response.raise_for_status()

        # Parse the response
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        error_msg = f"API request failed: {e}"
        print(f"Error: {error_msg}")
        return f"[Error: {error_msg}]"
    except (KeyError, IndexError) as e:
        error_msg = f"Failed to parse API response: {e}"
        print(f"Error: {error_msg}")
        return f"[Error: {error_msg}]"
