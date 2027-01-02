from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

loader = PyPDFLoader('shilpa_a_little_universe.pdf')
docs = loader.load()
print(docs)
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)