from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

vector_storage = r"vector_database"

embedding_model = HuggingFaceEmbeddings(model_name = "BAAI/bge-base-en-v1.5")

vector_store = Chroma(
    collection_name="UAE_LAWS",
    embedding_function=embedding_model,
    persist_directory=vector_storage,
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)