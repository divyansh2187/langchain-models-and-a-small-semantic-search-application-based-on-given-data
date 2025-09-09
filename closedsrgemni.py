import os
from dotenv import load_dotenv
from google import genai

# Load .env variables
load_dotenv()

# Get API key
api_key = os.getenv("GEMINI_API_KEY")

# Create client
client = genai.Client(api_key=api_key)

# Example request
resp = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Write a short 2-line haiku about tea."
)

print("=== Gemini response ===")
print(resp.text)
