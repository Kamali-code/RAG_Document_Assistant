
import requests

print("Testing Ollama connection...")

try:
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5:0.5b",
            "prompt": "Explain artificial intelligence in two sentences.",
            "stream": False,
            "options": {
                "num_predict": 100
            }
        },
        timeout=(10, 600)
    )

    response.raise_for_status()

    answer = response.json()["response"]

    print("\nAI ANSWER:")
    print(answer)

except Exception as e:
    print("\nERROR:")
    print(e)
