# ==========================================
# AI Semantic Search Engine
# Session 04 Assignment
# ==========================================

# Import required libraries

import chromadb

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 60)
print("🧠 AI SEMANTIC SEARCH ENGINE")
print("=" * 60)

# Load the embedding model

print("Loading AI model...")
# Load the pre-trained sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Model loaded successfully!")
# ==========================================
# Knowledge Base
# ==========================================

knowledge_base = [

    "Artificial intelligence enables computers to perform tasks that usually require human intelligence.",

    "Machine learning allows systems to learn from data without being explicitly programmed.",

    "Deep learning uses neural networks with multiple hidden layers to solve complex problems.",

    "Natural language processing helps computers understand and generate human language.",

    "Computer vision enables machines to recognize objects, faces, and scenes in images.",

    "Reinforcement learning teaches an agent through rewards and penalties.",

    "Generative AI can create text, images, music, and computer code.",

    "Embeddings convert words and sentences into numerical vectors that capture their meaning.",

    "Vector databases efficiently store embeddings for semantic similarity searches.",

    "Retrieval-Augmented Generation combines information retrieval with large language models.",

    "Fine-tuning adapts a pre-trained model to perform better on a specific task.",

    "Transformers are deep learning architectures that excel at understanding sequential data."

]
# ==========================================
# Create Embeddings
# ==========================================

print("\nCreating embeddings...")

embeddings = model.encode(knowledge_base).tolist()

print(f"Created embeddings for {len(embeddings)} sentences.")
# ==========================================
# Create ChromaDB Collection
# ==========================================

print("\nCreating ChromaDB collection...")

# Create an in-memory ChromaDB client
chroma_client = chromadb.Client()

# Create a collection to store our knowledge base
collection = chroma_client.create_collection(name="ai_knowledge")

# Store documents and their embeddings
collection.add(
    ids=[str(i) for i in range(len(knowledge_base))],
    documents=knowledge_base,
    embeddings=embeddings
)

print("Knowledge base stored successfully in ChromaDB!")

# ==========================================
# Semantic Search Function
# ==========================================

def semantic_search(query):
    """
    Search the knowledge base using semantic similarity.
    """

    # Convert the query into an embedding
    query_embedding = model.encode(query).tolist()

    # Search ChromaDB for the top 3 similar documents
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    # Display the results
    print("\n" + "=" * 60)
    print("🤖 AI Semantic Search Engine")
    print("=" * 60)
    print(f"🔍 Query: {query}")
    print("=" * 60)

    for i, (document, distance) in enumerate(
            zip(results["documents"][0], results["distances"][0]), start=1
    ):
        print(f"\n📄 Top Result {i}")
        print("-" * 40)
        print(document)
        print(f"Vector Distance: {distance:.4f}")


# ==========================================
# Test Queries
# ==========================================

queries = [
    "How do computers recognize pictures?",
    "How can AI create artwork?",
    "How do machines learn from experience?",
    "What stores vectors for similarity search?",
    "How do computers understand human language?"
]

for query in queries:
    semantic_search(query)

# ==========================================
# Cosine Similarity Explorer
# ==========================================

print("\n" + "=" * 60)
print("COSINE SIMILARITY EXPLORER")
print("=" * 60)

sentence_pairs = [
    (0, 1),
    (1, 2),
    (3, 4),
    (7, 8),
    (9, 10)
]

for first, second in sentence_pairs:

    similarity = cosine_similarity(
        [embeddings[first]],
        [embeddings[second]]
    )[0][0]

    print("\n" + "-" * 70)
    print("Sentence A:")
    print(knowledge_base[first])

    print("\nSentence B:")
    print(knowledge_base[second])

    print(f"\nSimilarity Score: {similarity:.4f}")

# ==========================================
# Reflection Questions
# ==========================================

# 1. Did any query return a wrong or surprising result?
# Yes. Some queries returned related AI concepts instead of an exact match
# because semantic search focuses on meaning rather than exact keywords.

# 2. What would happen if you used a model with only 384 dimensions instead
# of 1536?
# A smaller embedding model is faster and uses less memory, but it may capture
# less semantic information, resulting in slightly lower search accuracy.

# 3. Why is it critical to use the same embedding model for both documents
# and queries?
# The same embedding model ensures both documents and queries exist in the same
# vector space. Different models produce incompatible embeddings, leading to
# inaccurate similarity results.