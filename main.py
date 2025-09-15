import os
import asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import chain
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import DashScopeEmbeddings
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
    print(f"Doc length: {len(docs)}\n")
    print(f"Metadata:\n{docs[2].metadata}\n")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    all_splits = text_splitter.split_documents(docs)
    print(f"split length: {len(all_splits)}\n")
    print(f"split content [1]:\n{all_splits[1].page_content}\n")

    dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dashscope_api_key=dashscope_api_key,
        max_retries=2
    )
    
    vector_page_1 = embeddings.embed_query(all_splits[1].page_content)
    vector_page_2 = embeddings.embed_query(all_splits[2].page_content)
    print(f"Vector length: {len(vector_page_1)}\n")
    assert len(vector_page_1) == len(vector_page_2)

    doc_texts = [doc.page_content for doc in all_splits]
    print(f"Doc text length: {len(doc_texts)}\n")
    vector_doc = embeddings.embed_documents(doc_texts)
    print(f"Vector length of Doc: {len(vector_doc)}\n")

    vector_store = InMemoryVectorStore(embeddings)
    ids = vector_store.add_documents(documents=all_splits)
    question01 = "What are the advantages of Vite?"
    results = vector_store.similarity_search(question01)
    print(f"=> Q: {question01}:\n{len(results)}\n")
    print(f"{results[0]}\n")
    # print(f"{results[1]}\n")

    question02 = "How can MCP(Model Context Protocol) help us in AI days?"
    results = vector_store.similarity_search_with_score(question02)
    doc, score = results[0]
    print(f"=> Q: {question02}")
    print(f"Score: {score}\n")
    print(f"{doc}\n")

    question03 = "Why would you recommend using GitLab CI/CD?"
    vector_question03 = embeddings.embed_query(question03)
    results_q03 = vector_store.similarity_search_by_vector(vector_question03)
    print(f"=> Q: {question03}")
    print(results_q03[0])

    @chain
    def retriever(query: str) -> list[Document]:
        return vector_store.similarity_search(query, k=1)

    print(f"\n=> retriever.batch:\n{retriever.batch([question01, question02, question03])}\n")

    retriever_from_vector_store = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 1}
    )
    print(f"\n=> retriever_from_vector_store.batch:\n{retriever_from_vector_store.batch([question01, question02, question03])}\n")

def main():
    work_with_docs()

    # chat_in_stream()

if __name__ == "__main__":
    main()
