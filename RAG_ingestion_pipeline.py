import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib

data_path = r"data" # This is the path where the data is stored
vector_storage = r"vector_database"

# Load the data
Loader = PyPDFDirectoryLoader(data_path)


# Convert it into a document datastructure
document = Loader.load()

# Adding MetaData to the document to give it more info.
for doc in document:
    doc.metadata["doc_type"] = "pdf"
    doc.metadata["filename"] = os.path.basename(doc.metadata["source"])
    doc.metadata["language"] = "English"

# Creating an object to set the split
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    length_function=len,
)

chunk = text_splitter.split_documents(document)


embedding_model = HuggingFaceEmbeddings(model_name = "BAAI/bge-base-en-v1.5")


vector_store = Chroma(
    collection_name="UAE_LAWS",
    embedding_function=embedding_model,
    persist_directory=vector_storage,
)

# Giving the chunks ids to prevent duplication
def generate_id(doc):
    return hashlib.md5(doc.page_content.encode()).hexdigest()
ids = [generate_id(doc) for doc in chunk]


vector_store.add_documents(documents=chunk, ids = ids)