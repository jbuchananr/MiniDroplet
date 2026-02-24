import requests

# MLX LM server endpoint
API_URL = "http://localhost:8080/v1/chat/completions"

prev_context = []

while True:
    input_prompt = input("-> ")

    if input_prompt.lower() == "q":
        break

    prompt = f'''
    Summarize this: {input_prompt}

    List any action items as
    '''

    # Prepare the API request
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "top_k": 50,
        "top_p": 0.1,
        "repetition_penalty": 1.05,
        "max_tokens": 512
    }

    try:
        # Make the API call
        response = requests.post(API_URL, headers={"Content-Type": "application/json"}, json=payload)
        response.raise_for_status()

        # Parse the response
        result = response.json()
        response_text = result["choices"][0]["message"]["content"]

        print(response_text, flush=True)
        prev_context.append({'you': response_text})
    except requests.exceptions.RequestException as e:
        print(f"Error calling API: {e}")
    except (KeyError, IndexError) as e:
        print(f"Error parsing response: {e}")

# from langchain_community.llms.mlx_pipeline import MLXPipeline

# pipe = MLXPipeline.from_model_id(
#     "mlx-community/quantized-gemma-2b-it",
#     pipeline_kwargs={"max_tokens": 200, "temp": 0.1},
# )