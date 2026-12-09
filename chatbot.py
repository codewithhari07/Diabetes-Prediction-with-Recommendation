from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY
from rag import retrieve_context

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.2
)


def _content_to_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                text_parts.append(block["text"])

        if text_parts:
            return "\n".join(text_parts)

    raise TypeError("The AI response did not contain text content.")


def ask_ai(patient_data, prediction, question):

    context, sources = retrieve_context(question)

    prompt = f"""
You are an AI healthcare assistant.

Patient Information:

{patient_data}

Prediction:

{prediction}

Medical Context:

{context}

Question:

{question}

Instructions:

1. Use the provided medical context.
2. Explain in simple language.
3. Never prescribe medication.
4. Recommend consulting a doctor when appropriate.
"""

    response = llm.invoke(prompt)

    return _content_to_text(response.content), sources