from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 512,
        "temperature": 0.7,
        "do_sample": True
    }
)


model = ChatHuggingFace(llm=llm)

# 1st prompt ->detailed report

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=['topic']
)


#2nd Prompt ->summary

template2 = PromptTemplate(
    template='Write a five line summary on the following text. /n {text}',
    input_variables=['text']
)

prompt1 = template1.invoke({'topic': 'black hole'})
result = model.invoke(prompt1)


prompt2 = template2.invoke({'text': result.content})
result1 = model.invoke(prompt2)

print(result1.content)