from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding= GoogleGenerativeAIEmbeddings(model='gemini-embedding-001', dimension=300)
documents = [
    "Virat Kohli is an Indian Cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skils."
]
query = 'tell me about Virat Kohli'

doc_embeddings= embedding.embed_documents(documents)
query_embedings = embedding.embed_query(query)

scores=cosine_similarity([query_embedings], doc_embeddings)[0]
index,score= sorted(list(enumerate(scores)), key =lambda x:x[1])[-1]

print(documents[index])
print("similarity score: ", score)