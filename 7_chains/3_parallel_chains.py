from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
load_dotenv()



model1 = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

model2 = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate a 5 short ques ans from the following text. \n {text}',
    input_variables=['text']
)

prompt3= PromptTemplate(
    template='Merge the provided notes and quiz into a single document \n notes ->{notes} and quiz -> {quiz}',
    input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser 

chain = parallel_chain | merge_chain
text = '''
Narendra Modi

Narendra Modi

Narendra Damodardas Modi is an Indian politician who has served as the Prime Minister of India since May 2014. He was born on 17 September 1950 in Vadnagar, Gujarat. Before becoming Prime Minister, he served as the Chief Minister of Gujarat from 2001 to 2014.

He is a member of the Bharatiya Janata Party (BJP). During his tenure as Prime Minister, his government has introduced and implemented several initiatives, including Digital India, Make in India, Swachh Bharat Abhiyan, and Pradhan Mantri Jan Dhan Yojana.

His administration has also focused on infrastructure development, digital payments, manufacturing, foreign relations, and economic reforms. His tenure has attracted both support and criticism regarding economic policies, social issues, governance, and institutional developments.

Narendra Modi is one of the prominent figures in contemporary Indian politics and has played a significant role in shaping India's domestic and international political landscape.'''
result = chain.invoke({'text': text})
print(result)