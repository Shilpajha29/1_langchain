from langchain_community.document_loaders import CSVLoader
loader = CSVLoader(file_path='shilpa_a_little_universe.csv')

docs = loader.load()

print(docs[0])
print(len(docs))