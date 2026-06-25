import chromadb
import json

# 1. Trỏ vào thư mục DB của bạn
chroma_client = chromadb.PersistentClient(path="./chroma_cv_db")

# 2. Lấy collection ra
collection = chroma_client.get_collection(name="cv_collection")

# 3. Đếm tổng số Chunk (Vector)
total_chunks = collection.count()
print(f"📦 Tổng số Vector (Chunks) đang có trong DB: {total_chunks}")

# 4. Đếm số lượng CV thực tế (Dựa vào cv_id trong metadata)
# Lấy toàn bộ metadata ra để đếm số lượng cv_id duy nhất
all_data = collection.get(include=["metadatas"])
unique_cv_ids = set()

for meta in all_data['metadatas']:
    if meta and 'cv_id' in meta:
        unique_cv_ids.add(meta['cv_id'])

print(f"📄 Tổng số lượng CV gốc thực tế: {len(unique_cv_ids)}")

# 5. (Tùy chọn) In thử 1 chunk đầu tiên ra xem mặt mũi thế nào
if total_chunks > 0:
    print("\n🔍 Xem thử 1 record đầu tiên (Bỏ qua mảng số Vector để dễ đọc):")
    peek_data = collection.peek(1)
    
    # Chỉ bóc lấy các trường cần thiết để in
    sample_display = {
        "id": peek_data["ids"][0] if peek_data["ids"] else None,
        "document": peek_data["documents"][0] if peek_data["documents"] else None,
        "metadata": peek_data["metadatas"][0] if peek_data["metadatas"] else None
    }
    
    print(json.dumps(sample_display, indent=2, ensure_ascii=False))