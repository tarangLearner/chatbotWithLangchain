from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langserve import add_routes
import uvicorn
import os
from langchain_community.llms import Ollama
from dotenv import load_dotenv

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
langchain_api_key = os.getenv("LANGCHAIN_API_KEY")

if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key
if langchain_api_key:
    os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
    # langsmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"



app = FastAPI(
    title="Langchain Chatbot with Groq", 
    version="0.1.0",
    description="A simple chatbot API using Langchain and Groq"
)


add_routes(
    app,
    ChatGroq(),
    path="/groq"
)

model = ChatGroq()
llm = Ollama(model="llama3.1")


prompt1 = ChatPromptTemplate.from_template(
    "Write me a essay about {topic} with 100 words."
)

prompt2 = ChatPromptTemplate.from_template(
    "Write me a poem about {topic} with 100 words."
)


add_routes(
    app,
    prompt1 | model,
    path="/essay"
)

add_routes(
    app,
    prompt2 | llm,
    path="/poem"
)



if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)