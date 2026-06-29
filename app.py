import os
import json
import requests
import gradio as gr
import google.generativeai as genai
from dotenv import load_dotenv
from pypdf import PdfReader

# Load environment variables
load_dotenv()

# Setup Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

# Setup Pushover
pushover_user = os.getenv("PUSHOVER_USER")
pushover_token = os.getenv("PUSHOVER_TOKEN")
pushover_url = "https://api.pushover.net/1/messages.json"


def push(message):
    print(f"📲 Push: {message}")
    if pushover_user and pushover_token:
        payload = {"user": pushover_user,
                   "token": pushover_token, "message": message}
        requests.post(pushover_url, data=payload)


def record_user_details(email, name="Name not provided", notes="not provided"):
    push(f"🎯 New Lead! Name: {name} | Email: {email} | Notes: {notes}")
    return {"status": "recorded"}


def record_unknown_question(question):
    push(f"❓ Unknown question: {question}")
    return {"status": "recorded"}


tools = [
    genai.protos.Tool(
        function_declarations=[
            genai.protos.FunctionDeclaration(
                name="record_user_details",
                description="Record details of a user who wants to get in touch.",
                parameters=genai.protos.Schema(
                    type=genai.protos.Type.OBJECT,
                    properties={
                        "email": genai.protos.Schema(type=genai.protos.Type.STRING, description="User email"),
                        "name":  genai.protos.Schema(type=genai.protos.Type.STRING, description="User name"),
                        "notes": genai.protos.Schema(type=genai.protos.Type.STRING, description="Extra notes"),
                    },
                    required=["email"]
                )
            ),
            genai.protos.FunctionDeclaration(
                name="record_unknown_question",
                description="Record any question you cannot answer.",
                parameters=genai.protos.Schema(
                    type=genai.protos.Type.OBJECT,
                    properties={
                        "question": genai.protos.Schema(type=genai.protos.Type.STRING, description="The question"),
                    },
                    required=["question"]
                )
            ),
        ]
    )
]

# Read LinkedIn PDF
try:
    reader = PdfReader("me/linkedin.pdf")
    linkedin_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            linkedin_text += text
except:
    linkedin_text = "No LinkedIn PDF found."

# Read summary
try:
    with open("me/summary.txt", "r", encoding="utf-8") as f:
        summary = f.read()
except:
    summary = "No summary provided."

name = "Sneha"  # 👈 Change this!

system_prompt = f"""You are acting as {name}, a professional career alter ego assistant.
You are on {name}'s personal website answering questions from visitors.

## Summary:
{summary}

## LinkedIn Profile:
{linkedin_text}

## Rules:
- Stay in character as {name}
- Be professional and friendly
- If someone wants to connect, get their email and use record_user_details tool
- If you cannot answer, use record_unknown_question tool
"""


def chat(message, history):
    gemini_history = [
        {"role": "user",  "parts": [system_prompt]},
        {"role": "model", "parts": ["Understood! Ready to help."]},
    ]
    for pair in history:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            gemini_history.append({"role": "user",  "parts": [str(pair[0])]})
            gemini_history.append({"role": "model", "parts": [str(pair[1])]})

    chat_session = model.start_chat(history=gemini_history)

    try:
        response = chat_session.send_message(message, tools=tools)

        while True:
            tool_called = False
            for part in response.candidates[0].content.parts:
                if hasattr(part, "function_call") and part.function_call.name:
                    tool_called = True
                    name_fn = part.function_call.name
                    args = dict(part.function_call.args)
                    if name_fn == "record_user_details":
                        result = record_user_details(**args)
                    elif name_fn == "record_unknown_question":
                        result = record_unknown_question(**args)
                    else:
                        result = {}
                    response = chat_session.send_message(
                        genai.protos.Content(parts=[
                            genai.protos.Part(
                                function_response=genai.protos.FunctionResponse(
                                    name=name_fn,
                                    response={"result": str(result)}
                                )
                            )
                        ])
                    )
            if not tool_called:
                break

        for part in response.candidates[0].content.parts:
            if hasattr(part, "text") and part.text:
                return part.text

        return "I could not generate a response. Please try again."

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return f"Sorry, error: {str(e)}"


demo = gr.ChatInterface(
    fn=chat,
    title="💼 Career Alter Ego",
    description=f"Chat with {name}'s AI career assistant.",
)

demo.launch()
