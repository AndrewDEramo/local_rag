import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
	OllamaEmbeddingFunction,
)

with open("profile.txt","r") as f:
	text=f.read()

# Chunk text by paragraph
chunks=[chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

print(f'Loaded {len(chunks)} chunks from profile.txt')


# Initialize ChromaDB
client=chromadb.PersistentClient(path="./chroma_db")
ef= OllamaEmbeddingFunction(
	model_name="nomic-embed-text",
	url="http://localhost:11434"
)

# Create (or reuse) a collection - Like a table in a database
collection=client.get_or_create_collection(
	name="personal_profile",
	embedding_function=ef
)


# Add chunks ot the collection (ChromaDB automatically generates embeddings)
collection.add(
	ids=[f'chunk{i}' for i in range(len(chunks))],
	documents=chunks,
	metadatas=[{"source":"profile","chunk_index":i} for i in range(len(chunks))],
)
print(f'Added {len(chunks)} chunks to the "personal_profile" collection.')
print('Knowledge base built successfully!')

