from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

json_schema ={
        "title":"Review",
        "description": "review of the product",
        "type": "object",
        "properties": {
            "key_themes" :{
                "type": "array",
                "items": {
                    "type": "string"
                },
                "description": "Write down all the key themes discussed in the reviewin a list"
            },
            "summary":{
                "type": "string",
                "description": "A brief summary of the review"
            },
            "sentiment":{
                "type": "string",
                "enum": ["pos", "neg"],
                "description":"Return sentiment of the review either positive, negative or neutral"
            },
            "pros":{
                "type": ["array", "null"],
                "items":{
                    "type": "string"
                },
                "description":"Write down all the pros inside a list"
            },
            "cons":{
                "type": ["array", "null"],
                "items":{
                    "type": "string"
                },
                "description":"Write down all the cons inside a list"
            }
        },
        "required":["key_themes", "summary", "sentiment"]
    }

   
    
structured_model = model.with_structured_output(json_schema)

result = structured_model.invoke("""The boAt Airdopes 141 offers good value for money with decent sound quality, 
comfortable fit, and impressive battery backup. The bass is quite strong, making it enjoyable 
for music and casual entertainment. The earbuds are lightweight and easy to carry around. However, 
microphone quality could be better during calls, especially in noisy environments. Overall, 
it's a good choice for everyday use if you're looking for affordable wireless earbuds.""")

print(result)