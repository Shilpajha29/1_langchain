from  dotenv import load_dotenv
from langchain_openai import OpenAI

load_dotenv()

llm = OpenAI(model="gpt-4.1-mini")

result = llm.invoke("What is the capital of India")

print(result)