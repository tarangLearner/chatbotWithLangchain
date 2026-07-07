import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import streamlit as st


load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
langchain_api_key = os.getenv("LANGCHAIN_API_KEY")

if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key
if langchain_api_key:
    os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
    # langsmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"


# pROMPT

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please response to the user queries"),
        ("human", "Questions: {question}"),
    ]
)

# streamlit framework
st.title("Langchain Chatbot with Groq")
input_text = st.text_input("Enter your question here")

# openAI LLM
llm = ChatGroq(model="qwen/qwen3-32b")
output_parser = StrOutputParser()
chain=prompt | llm | output_parser


if input_text:
    with st.spinner("Generating response..."):
        response = chain.invoke({"question": input_text})
    st.write(response)