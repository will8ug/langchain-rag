import os
import asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

def chat_in_stream():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    print("API Key:", api_key)

    model = ChatOpenAI(
        model="deepseek-chat",
        openai_api_key=api_key,
        openai_api_base="https://api.deepseek.com",
        temperature=0.7
    )

    template = """
    Please tell me a joke about {input} in Chinese
    """
    prompt = ChatPromptTemplate.from_template(template)

    chain = prompt | model | StrOutputParser()

    async def async_stream():
        async for chunk in chain.astream("ball"):
            print(chunk, end="", flush=True)

    asyncio.run(async_stream())

def work_with_docs():
    file_path = "resources/technology_radar_en.pdf"
    loader = PyPDFLoader(file_path)

    docs = loader.load()
    print(len(docs))
    print(docs[2].metadata)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    all_splits = text_splitter.split_documents(docs)

    print(len(all_splits))

def main():
    work_with_docs()

    chat_in_stream()

if __name__ == "__main__":
    main()
