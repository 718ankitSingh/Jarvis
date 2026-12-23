import os
from dotenv import load_dotenv
from mem0 import Memory

#Loading enviroment variables
load_dotenv()

#Mem0 Configuration:

config = {
    "version": "v1.1",

    #1. LLM configuration:-
    "llm": {
        "provider": "gemini",
        "config": {
            "api_key": os.getenv("GEMINI_API_KEY"),
            "model": "gemini-3.1-flash-lite",
            "temperature": 0.3
        }
    },
    #2. Embedding
    "embedder": {
        "provider": "huggingface",
        "config" : {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dims": 384
        }
    },
    #3. Vector database configuration
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "mem0_memories",
            "path": "./chroma_db"
        }
    } 
}
print("========================================================\n\n\n")

# Create Mem0 memory client
mem_client = Memory.from_config(config)

#print("Mem0 successfully initialized...")



# 1. Add conversation to Mem0

# user_id = "ankit_001"

# messages = [
#     {
#         "role": "user",
#         "content": "My name is Ankit. I am learning Python and LangGraph."
#     },
#     {
#         "role": "assistant",
#         "content": "Nice to meet you, Ankit! Keep learning Python and LangGraph."
#     }
# ]

# result = mem_client.add(
#     messages,
#     user_id=user_id
# )

# print("\nMemories Added:")
# print(result)


# # 2. Search relevant memories

# search_result = mem_client.search(
#     query="What programming languages and technologies am I learning?",
#     filters={"user_id": user_id}
# )

# print("\nRetrieved Memories:")

# for item in search_result.get("results", []):
#     print(item["memory"])


# # 3. Retrieve all memories

# all_memories = mem_client.get_all(
#     filters={"user_id": user_id}
# )

# print("\nAll Stored Memories:")
# print(all_memories)
