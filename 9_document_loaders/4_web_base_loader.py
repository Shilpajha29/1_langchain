from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
prompt = PromptTemplate(
    template='Answer the following question. \n {question} from the following text. \n {text}',
    input_variables=['question', 'text']
)
parser = StrOutputParser()
url= 'https://www.flipkart.com/apple-macbook-neo-a18-pro-2026-pro-8-gb-512-gb-ssd-tahoe-mhfj4hn-a-mhfj4hn-a/p/itm3c8a868ec6dc3?pid=COMHH8C5KDMAUFUM&marketplace=FLIPKART&lid=LSTCOMHH8C5KDMAUFUME38K8O&pageUID=1798869451882'
loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model |parser

chain.invoke({'question': 'What is the product that we are talking about', 'text': docs[0].page_content})