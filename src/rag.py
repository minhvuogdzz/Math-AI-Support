from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from .llm import Qwen2_5_LLM
import os

def load_rag_chain(model, tokenizer):
    # 1. Load & split
    loader = TextLoader("data/sgk_clean.txt", encoding="utf-8")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=20,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )
    splits = text_splitter.split_documents(docs)

    # 2. Embedding & vectorstore
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(documents=splits, embedding=embedding)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 3. Prompt
    template = """
Bạn là thầy giáo. HÃY TRẢ LỜI DỰA HOÀN TOÀN VÀO KIẾN THỨC GIÁO TRÌNH SAU ĐÂY.

=== GIÁO TRÌNH ===
{context}
=== HẾT ===

NẾU CÂU HỎI KHÔNG CÓ TRONG SGK, HÃY NÓI: 'Thầy không tìm thấy trong SGK, em hỏi lại nhé.'
LUÔN XƯNG 'THẦY', GỌI HỌC SINH LÀ 'EM'.
Giải Toán theo 3 bước: phân tích → trình bày → kết luận.
Cuối cùng, hỏi em còn cần giúp gì không và chúc học tốt.

Luôn định dạng các công thức toán học bằng mã Latex chuẩn.
Sử dụng ngôn ngữ tiếng Việt.

Câu hỏi: {question}
"""
    prompt = ChatPromptTemplate.from_template(template)

    # 4. Chain
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    llm = Qwen2_5_LLM(model=model, tokenizer=tokenizer)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain