from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class Review(TypedDict):
    key_themes: Annotated[list[str], 'Write down all the key themes discussed in the reviewin a list']
    summary: Annotated[str, 'A brief summary of the review']
    sentiment: Annotated[Literal['pos', 'neg'], 'Return sentiment of the review either positive, negative or neutral']
    pros: Annotated[Optional[list[str]], 'Write down all the pros inside a list']
    cons: Annotated[Optional[list[str]], 'Write down all the cons inside a list']

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""The boAt Airdopes 141 offers good value for money with decent sound quality, 
comfortable fit, and impressive battery backup. The bass is quite strong, making it enjoyable 
for music and casual entertainment. The earbuds are lightweight and easy to carry around. However, 
microphone quality could be better during calls, especially in noisy environments. Overall, 
it's a good choice for everyday use if you're looking for affordable wireless earbuds.""")

print(result)