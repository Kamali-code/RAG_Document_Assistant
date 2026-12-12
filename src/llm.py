
import requests


def generate_answer(question, context):

    # Keep the prompt manageable for the local model
    context = context[:5000]

    prompt = f"""
You are a document question-answering assistant.

Answer the user's question using the information
provided in the uploaded documents.

IMPORTANT RULES:
1. Use information from all relevant document sections.
2. Combine information from different documents when needed.
3. Do not invent facts or information.
4. If information is missing, clearly mention that.
5. Give a clear and simple answer.
6. Avoid unnecessary repetition.

DOCUMENT INFORMATION:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    try:

        response = requests.post(
            "http://localhost:11434/api/generate",

            json={
                "model": "qwen2.5:0.5b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 180,
                    "num_ctx": 4096
                }
            },

            timeout=(10, 600)
        )

        response.raise_for_status()

        return response.json()["response"]

    except requests.exceptions.Timeout:

        return (
            "The AI model is taking too long to respond. "
            "Please try a shorter or more specific question."
        )

    except requests.exceptions.RequestException as e:

        return f"Unable to connect to Ollama: {str(e)}"
