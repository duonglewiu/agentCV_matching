import os
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Đọc file Markdown chứa khung năng lực của bạn
with open("hr_scoring_rubric.md", "r", encoding="utf-8") as f:
    markdown_document = f.read()

# 2. Báo cho LangChain biết "lưỡi dao" sẽ cắt ở những thẻ nào
# Ở đây ta quy định cắt theo thẻ Header 1 (một dấu #)
headers_to_split_on = [
    ("#", "Criteria_Type"), 
]

# 3. Tiến hành cắt (Chunking)
markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
md_header_splits = markdown_splitter.split_text(markdown_document)

# In thử ra màn hình xem nó cắt thông minh như thế nào nhé
print(f"📦 Tổng số khối (chunks) cắt được: {len(md_header_splits)}\n")
for i, chunk in enumerate(md_header_splits[:2]): # Xem thử 2 khối đầu
    print(f"--- Chunk {i+1} ---")
    print(f"🏷️ Metadata (Nhãn dán): {chunk.metadata}")
    print(f"📄 Nội dung: {chunk.page_content[:150]}...\n")

# 4. Lưu vào ChromaDB
print("⏳ Đang nhúng (Embedding) và lưu vào Database...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Kết nối vào thư mục DB cũ, NHƯNG tạo một Ngăn chứa (Collection) hoàn toàn mới
vector_store = Chroma(
    persist_directory="./chroma_cv_db", 
    collection_name="rubric_collection", # <-- TÊN NGĂN CHỨA MỚI
    embedding_function=embeddings
)

# Chèn các khối tài liệu vào DB
vector_store.add_documents(documents=md_header_splits)

print("✅ Hoàn tất! Khung năng lực đã được đưa vào hệ thống sẵn sàng cho Agent Offline!")