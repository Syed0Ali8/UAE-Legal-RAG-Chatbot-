from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from Retriever import retriever

model = OllamaLLM(model="llama3.2")

template = """
You are an expert system which answers questions based on the information given to you.
When answering questions about laws in the UAE you can not use your internal knowledge,
but only make use of the information given to you.
You always should answer formally, and in human tone. 
If anyone asks you questions other than law you have to tell them that you are made strickly just to answer about law. 
You can answer back normal human greetings.

Here is the question: {question}

Here are some relevant information: {information}

"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n")
    question = input("Ask Me (Quit to leave): ")
    print("\n")
    if question.lower() == "quit":
        break
    
    information = retriever.invoke(question)
    result = chain.invoke({"information": information, "question": question})
    print(result)