from google import genai
from config import GEMINI_API_KEY, GEMINI_MODEL, TEMPERATURE, MAX_OUTPUT_TOKENS

_client = None

def get_client():
    global _client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client

def generate_answer(question, context):
    prompt = f"""You are a document-grounded assistant.
Use ONLY the context below to answer the user's question.
If the context does not contain the answer, say:
"I could not find the answer in the knowledge base."
Do not invent facts. Include the source filename(s) when relevant.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    response = get_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={
            "temperature": TEMPERATURE,
            "max_output_tokens": MAX_OUTPUT_TOKENS
        }
    )
    return (response.text or "").strip()
