import requests
import json
import os

url = "http://localhost:8000/generate-sql"
payload = {
    "question": "what is the order value for march month",
    "history": []
}

try:
    response = requests.post(url, json=payload)
    data = response.json()
    with open("response_debug.json", "w") as f:
        json.dump(data, f, indent=2)
    print("Response saved to response_debug.json")
except Exception as e:
    print(f"Error: {e}")
