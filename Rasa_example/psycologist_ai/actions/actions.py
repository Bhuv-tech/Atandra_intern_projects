# This files contains your custom actions which can be used to run
# custom Python code.
#
# See this guide on how to implement these action:
# https://rasa.com/docs/rasa/custom-actions


# This is a simple example for a custom action which utters "Hello World!"

# from typing import Any, Text, Dict, List
#
# from rasa_sdk import Action, Tracker
# from rasa_sdk.executor import CollectingDispatcher
#
#
# class ActionHelloWorld(Action):
#
#     def name(self) -> Text:
#         return "action_hello_world"
#
#     def run(self, dispatcher: CollectingDispatcher,
#             tracker: Tracker,
#             domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
#
#         dispatcher.utter_message(text="Hello World!")
#
#         return []
'''
from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from openai import OpenAI
import os

# Initialize OpenAI client (API key must be set as env variable)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class ActionAIPsychologist(Action):
    """
    AI-powered psychologist action.
    Uses GPT to generate empathetic, ethical responses.
    """

    def name(self) -> Text:
        return "action_ai_psychologist"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any]
    ) -> List[Dict[Text, Any]]:

        user_message = tracker.latest_message.get("text", "")

        prompt = f"""
You are a senior clinical psychologist AI.

STRICT RULES:
- Be empathetic and calm.
- Do NOT diagnose or label disorders.
- Do NOT mention medical terms.
- Do NOT give medication advice.
- Ask at most ONE gentle question.
- Keep the response short and supportive.
- If user sounds distressed, validate feelings.
- If user sounds positive, reinforce coping and strength.

User message:
\"\"\"{user_message}\"\"\"

Respond like a human therapist.
"""

        try:
            response = client.responses.create(
                model="gpt-4o-mini",
                input=prompt
            )

            ai_text = response.output_text

        except Exception as e:
            # Safety fallback
            ai_text = (
                "I'm here with you. "
                "Sometimes it helps to pause and take a slow breath. "
                "Would you like to tell me a little more?"
            )

        dispatcher.utter_message(text=ai_text)

        return []
'''
'''chatgpt has only limited acces thus switched to local model'''

from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3"


class ActionAIPsychologist(Action):

    def name(self) -> Text:
        return "action_ai_psychologist"

    def run(
        self,
        dispatcher: CollectingDispatcher,
        tracker: Tracker,
        domain: Dict[Text, Any]
    ) -> List[Dict[Text, Any]]:

        # -------- Short-term memory (last 6 turns) --------
        events = tracker.events[-12:]
        conversation = []

        for event in events:
            if event.get("event") == "user":
                conversation.append(f"User: {event.get('text')}")
            elif event.get("event") == "bot":
                conversation.append(f"Bot: {event.get('text')}")

        context = "\n".join(conversation)

        user_message = tracker.latest_message.get("text")

        prompt = f"""

You are a senior clinical psychologist with decades of experience.

Speak calmly, thoughtfully, and with depth.

STRICT RULES:
- Do NOT name or label emotions.
- Do NOT say “you are feeling” or similar phrases.
- Do NOT diagnose or medicalize.
- Do NOT mention therapy techniques.
- Do NOT escalate to crisis support unless the user clearly expresses intent to harm themselves.
- Do NOT ask more than one gentle question, only if it truly helps.
- Avoid generic reassurance.
- Respond as part of an ongoing conversation, not a single message.

Your role is to reflect on meaning, causes, values, and human understanding. Help the user make sense of their reactions, not to fix them.

Use natural, human language.

Context of conversation:
\"\"\"{context}\"\"\" 

User message:
\"\"\"{user_message}\"\"\" 

Generate a thoughtful, reflective response that:
- Engages in meaningful dialogue
- Acknowledges the complexity of the topic
- Explores causes or human behavior if relevant
- Maintains conversational flow without overreach
"""


        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=60
            )

            reply = response.json().get("response", "").strip()

            if not reply:
                raise ValueError("Empty response from local model")

            dispatcher.utter_message(text=reply)

        except Exception:
            dispatcher.utter_message(
                text=(
                    "When people are exposed to stories of severe harm or injustice, "
                    "the mind often returns to questions of fairness, safety, and responsibility. "
                    "That kind of reaction grows from empathy and concern for others."
                )
            )

        return []
