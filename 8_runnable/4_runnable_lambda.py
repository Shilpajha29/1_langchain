from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_classic.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

prompt = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

parser = StrOutputParser()

def word_counter(text):
    return len(text.split())

joke_gen_chain= RunnableSequence(prompt, model, parser)

parallel_chain = RunnableParallel({
    'joke':  RunnablePassthrough(),
    'counter': RunnableLambda(word_counter)
})

final_chain= RunnableSequence(joke_gen_chain, parallel_chain)

final_chain.invoke({'topic': 'cricket'})