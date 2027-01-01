from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_classic.schema.runnable import RunnableSequence, RunnablePassthrough, RunnableBranch

load_dotenv()

prompt = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

prompt2= PromptTemplate(
    template='summaraize the text {text}',
    input_variables=['text']
)


model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

parser = StrOutputParser()

report_gen_chain = RunnableSequence(prompt, model, parser)

branch_chains = RunnableBranch(
    (lambda x: len(x.split())>200, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_gen_chain, branch_chains)

final_chain.invoke({'topic': 'AI'})