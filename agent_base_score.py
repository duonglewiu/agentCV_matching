import os
import json
import re
import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# Khởi tạo lại client Ollama cho Agent này
client = AsyncOpenAI(
    base_url=os.getenv("GROQ_API_BASE"), 
    api_key=os.getenv("GROQ_API_KEY")
)
# Thêm biến lưu địa chỉ API của Backend
BACKEND_WEBHOOK_URL = "http://14.9.0.21:5226/api/v1/cvs/quality-score"
# BACKEND_GET_SCORE_URL = "https://api.cv.nobisoft.com.vn/api/v1/cvs/quality-score"
# Khởi tạo kết nối vào kho Rubric (Chỉ chạy 1 lần khi start server)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
rubric_db = Chroma(
    persist_directory="./chroma_cv_db",
    collection_name="rubric_collection",
    embedding_function=embeddings
)

async def calculate_base_score_bg(cv_id: str, profile_data: dict):
    """
    Tiến trình ngầm: Nhận JSON profile, kéo luật chấm điểm từ ChromaDB (RAG),
    gọi LLM chấm điểm chi tiết 5 tiêu chí, và cập nhật vào Database của Backend.
    """
    print(f"\n[BACKGROUND TASK] ⏳ Bắt đầu chấm điểm Offline bằng RAG cho CV: {cv_id}")
    
    try:
        # --- BƯỚC 1: TRUY XUẤT LUẬT CHẤM ĐIỂM (RAG) ---
        job_position = profile_data.get("job_position", "IT Professional")
        
        # Tạo câu query để kéo cả tiêu chí chung lẫn tiêu chí riêng của vị trí này
        search_query = f"General Scoring Criteria and Specific Scoring Criteria for {job_position}"
        
        # Lấy ra 5 chunks sát nhất với yêu cầu
        retrieved_docs = rubric_db.similarity_search(search_query, k=5)
        rubric_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        
        # --- BƯỚC 2: THIẾT KẾ PROMPT KÈM LUẬT CHẤM ---
        prompt = f"""Bạn là Chuyên gia Nhân sự cấp cao. Hãy đánh giá hồ sơ ứng viên dưới đây.

    TÀI LIỆU TIÊU CHÍ CHẤM ĐIỂM CỦA CÔNG TY (RAG Context):
    {rubric_context}

    HỒ SƠ ỨNG VIÊN (JSON):
    {json.dumps(profile_data, ensure_ascii=False)}

    YÊU CẦU:
    1. Đọc kỹ tài liệu tiêu chí và đối chiếu với hồ sơ.
    2. Trích xuất chính xác 5 đầu điểm thành phần theo đúng các mức điểm quy định trong tài liệu.
    3. Tính tổng điểm (base_score) = Tổng của 5 điểm thành phần. (Tối đa 100 điểm).

    CHỈ TRẢ VỀ JSON ĐÚNG ĐỊNH DẠNG SAU (điểm tự chấm score dựa vào tài liệu), KHÔNG GIẢI THÍCH GÌ THÊM:
    {{
        "scores_breakdown": {{
            "basic_information": {{"score": 8, "reason": "Giải thích..."}},
            "self_evaluation": {{"score": 7, "reason": "Giải thích..."}},
            "education": {{"score": 12, "reason": "Giải thích..."}},
            "work_experience": {{"score": 25, "reason": "Giải thích..."}},
            "skills_specialties": {{"score": 30, "reason": "Giải thích..."}}
        }},
        "base_score": 82,
        "overall_reason": "Tóm tắt đánh giá nền tảng tổng quan chi tiết..."
    }}
    """

        messages = [
            {"role": "system", "content": "You are a strict technical HR evaluator. Output valid JSON only."},
            {"role": "user", "content": prompt}
        ]

        # --- BƯỚC 3: GỌI LLM CHẤM ĐIỂM ---
        response = await client.chat.completions.create(
            model=os.getenv("AGENT_BASE_SCORE_MODEL"), # <--- Mô hình cấu hình từ .env
            messages=messages,
            temperature=0.1 # Giữ nguyên temperature thấp để đảm bảo tính ổn định
        )
        
        raw_result = response.choices[0].message.content
        clean_text = re.sub(r'```json|```', '', raw_result).strip()
        score_result = json.loads(clean_text)
        
        score = score_result.get("base_score", 0)
        overall_reason = score_result.get("overall_reason", "")
        
        print(f"[BACKGROUND TASK] ✅ Chấm xong! CV {cv_id} đạt {score} điểm.")
        print(f"[BACKGROUND TASK] Tóm tắt: {overall_reason}")
        
        #--- BƯỚC 4: GỌI WEBHOOK SANG BACKEND ---
        # Payload giờ sẽ bao gồm cả tổng điểm và chi tiết 5 tiêu chí để BE lưu trữ
        payload = {
            "cv_id": cv_id,
            "quality_score": score,
            "quality_reason": overall_reason,
            "quality_details": score_result.get("scores_breakdown", {}) # Truyền nguyên cụm JSON chi tiết sang BE
        }
        # payload = {
        #     "cv_id": cv_id,
        #     "quality_score": score,
        #     "quality_reason": overall_reason,
        #     "quality_details": score_result.get("scores_breakdown", {}) 
        # }
        
        # # === MÔ PHỎNG TEST LOCAL (KHI BE CHƯA CÓ API) ===
        # print("\n🚀 [MOCKING WEBHOOK] Dữ liệu chuẩn bị bắn sang Backend:")
        # print(json.dumps(payload, indent=4, ensure_ascii=False))
        # print("-" * 50 + "\n")
        # Dùng httpx gọi sang BE một cách bất đồng bộ
        async with httpx.AsyncClient() as http_client:
            be_response = await http_client.post(BACKEND_WEBHOOK_URL, json=payload)
            
            if be_response.status_code == 200:
                print(f"[BACKGROUND TASK] 🚀 Đã gửi điểm CV {cv_id} cho Backend thành công!")
            else:
                print(f"[BACKGROUND TASK] ⚠️ Backend phản hồi lỗi: {be_response.text}")

    except Exception as e:
        print(f"[BACKGROUND TASK] ❌ Lỗi khi xử lý hoặc chấm điểm CV {cv_id}: {str(e)}")