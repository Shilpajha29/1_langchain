from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableBranch, RunnableLambda,RunnablePassthrough
from typing import Literal
load_dotenv()




model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description='Give the sentiment of the feedback')

parser = PydanticOutputParser(pydantic_object=feedback)
str_parser = StrOutputParser()
prompt1 = PromptTemplate(
    template='Classify the segment of the following feedback into positive or negative. \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser

prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback. \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback. \n {feedback}',
    input_variables=['feedback']
)
branch_chain = RunnableBranch(
    (lambda x:x['sentiment'].sentiment=='positive', prompt2 | model | str_parser),
    (lambda x:x['sentiment'].sentiment=='negative', prompt3 | model | str_parser),
    RunnableLambda(lambda x: "Could not found sentiment")
)

chain = (
    RunnablePassthrough.assign(sentiment=classifier_chain)
    | branch_chain
)
result = chain.invoke({'feedback': "This is a terrible phone."})

print(result)