from fastapi import FastAPI
import ai_service_v2
import agent_upload
import agent_matching 

# Khởi tạo app chính (Tổng công ty)
app = FastAPI(title="Hệ thống AI Tuyển Dụng Tổng Hợp")

# Gắn các đường dẫn từ các file con vào app chính
app.include_router(ai_service_v2.router, tags=["Search Nhanh"])
app.include_router(agent_upload.router, tags=["RAG Upload CV"])
app.include_router(agent_matching.router, tags=["RAG Matching Query"])
# Bạn có thể thêm 1 API check health ở đây để test server sống hay chết
@app.get("/")
def health_check():
    return {"status": "AI Service is running!"}