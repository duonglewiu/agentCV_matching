import json
import asyncio
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

router = APIRouter()

# --- LINK API TỪ BACKEND ĐỂ LẤY ĐIỂM ---
BACKEND_GET_SCORE_URL = "https://unvaried-drool-exfoliate.ngrok-free.dev/api/v1/cvs/quality-scores"

# --- SCHEMA ---
class MatchRequest(BaseModel):
    query: str = Field(..., example="Tìm Dev Python có kinh nghiệm PySpark")
    top_k: int = Field(default=5, description="Số lượng CV muốn trả về")
    offline_weight: float = Field(default=0.7, description="Trọng số điểm nền tảng (70%)")
    matching_weight: float = Field(default=0.3, description="Trọng số điểm sát Query (30%)")

# --- INIT ---
llm = ChatOpenAI(
    openai_api_base="http://172.26.0.1:11434/v1",
    openai_api_key="ollama",
    model_name="qwen2.5:3b",
    temperature=0.0 
)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = Chroma(
    persist_directory="./chroma_cv_db",
    collection_name="cv_collection",
    embedding_function=embeddings
)
parser = JsonOutputParser()

# --- PROMPTS ---
match_prompt = PromptTemplate(
    template="""Bạn là công cụ Matching Engine. CHỈ ĐÁNH GIÁ mức độ CV đáp ứng Yêu cầu (Query) của HR. Bỏ qua các yếu tố nền tảng không liên quan.
YÊU CẦU HR (QUERY): {query}
HỒ SƠ ỨNG VIÊN (CV JSON): {cv_json}

CHỈ TRẢ VỀ JSON:
{{
    "matching_score": 8.5,
    "matching_reason": "Giải thích 1 câu vì sao khớp/không khớp."
}}
""",
    input_variables=["query", "cv_json"]
)
agent_2_chain = match_prompt | llm | parser

summary_prompt = PromptTemplate(
    template="""Bạn là Giám đốc Nhân sự (HR Director). Hãy tổng hợp nhận xét dựa trên 2 nguồn điểm số sau:
- Điểm nền tảng (Offline Score): {offline_score}/10. Lý do: {offline_reason}
- Điểm phù hợp Query (Matching Score): {matching_score}/10. Lý do: {matching_reason}

Hãy viết ĐÚNG 1 CÂU kết luận (overall_conclusion) cực kỳ sắc bén bằng tiếng Việt, tư vấn xem có nên phỏng vấn ứng viên này không.

CHỈ TRẢ VỀ JSON:
{{
    "overall_conclusion": "Ứng viên có nền tảng vững chắc nhưng thiếu công nghệ lõi theo yêu cầu, có thể cân nhắc phỏng vấn vị trí thấp hơn."
}}
""",
    input_variables=["offline_score", "offline_reason", "matching_score", "matching_reason"]
)
agent_3_chain = summary_prompt | llm | parser

# --- HÀM GỌI API BACKEND LẤY ĐIỂM ---
async def fetch_offline_data_from_be(cv_ids: list):
    result = {}
    payload = {"cv_ids": cv_ids}
    
    try:
        async with httpx.AsyncClient() as http_client:
            response = await http_client.post(BACKEND_GET_SCORE_URL, json=payload)
            
            if response.status_code == 200:
                data = response.json().get("data", [])
                for item in data:
                    raw_score = item.get("quality_score")
                    result[item["cv_id"]] = {
                        "offline_score": float(raw_score) if raw_score is not None else 0.0,
                        "offline_reason": item.get("quality_reason") or "Không có nhận xét nền tảng."
                    }
            else:
                print(f"[MATCHING API] ⚠️ Lỗi khi lấy điểm từ BE: {response.status_code}")
                
    except Exception as e:
        print(f"[MATCHING API] ❌ Lỗi kết nối đến BE: {str(e)}")
        
    for cid in cv_ids:
        if cid not in result:
            result[cid] = {"offline_score": 0.0, "offline_reason": "Chưa có đánh giá hoặc lỗi hệ thống."}
            
    return result

# --- API ENDPOINT CHÍNH ---
@router.post("/api/v1/cv/match")
async def match_cvs_with_query(request: MatchRequest):
    print("\n" + "="*50)
    print(f"[DEBUG 1] Dữ liệu thực tế BE gửi sang: {request.model_dump()}")
    
    try:
        search_results = vector_store.similarity_search(request.query, k=15)
        print(f"[DEBUG 2] ChromaDB vớt được tổng cộng: {len(search_results)} chunks từ VectorDB.")
        
        chunk_cv_ids = [doc.metadata.get("cv_id") for doc in search_results]
        print(f"[DEBUG 3] Các chunk này thuộc về các CV_ID: {chunk_cv_ids}")
        
        unique_cvs = {}
        candidate_info = {} 
        for doc in search_results:
            cv_id = doc.metadata.get("cv_id")
            if cv_id and cv_id not in unique_cvs:
                unique_cvs[cv_id] = doc.metadata.get("full_profile_json")
                candidate_info[cv_id] = {
                    "name": doc.metadata.get("name", "Unknown"),
                    "job_position": doc.metadata.get("job_position", "Unknown")
                }
                
                # --- CHÚ Ý ---
                # Đoạn code break này đang bị TẮT để kiểm đếm tổng số CV trong DB. 
                # Sau khi test xong, bạn nhớ xóa dấu # ở 2 dòng dưới đi nhé!
                # if len(unique_cvs) == request.top_k:
                #     break
                    
        print(f"[DEBUG 4] Sau khi gom nhóm, tóm được: {len(unique_cvs)} CV duy nhất.")
        print(f"[DEBUG 5] Danh sách CV_ID chuẩn bị chấm điểm: {list(unique_cvs.keys())}")
        print("="*50 + "\n")

        if not unique_cvs:
            return {"status": "success", "message": "Không tìm thấy CV.", "data": []}

        cv_ids = list(unique_cvs.keys())

        match_tasks = [agent_2_chain.ainvoke({"query": request.query, "cv_json": unique_cvs[cid]}) for cid in cv_ids]
        
        match_evals, db_data = await asyncio.gather(
            asyncio.gather(*match_tasks),
            fetch_offline_data_from_be(cv_ids)
        )

        summary_tasks = []
        final_scores = []
        
        for i, cv_id in enumerate(cv_ids):
            match_res = match_evals[i] or {}
            offline_res = db_data.get(cv_id, {})
            
            raw_o_score = offline_res.get("offline_score")
            o_score = float(raw_o_score) if raw_o_score is not None else 0.0
            
            raw_m_score = match_res.get("matching_score")
            m_score = float(raw_m_score) if raw_m_score is not None else 0.0
            
            final_score = (o_score * request.offline_weight) + (m_score * request.matching_weight)
            final_scores.append(round(final_score, 2))
            
            summary_tasks.append(agent_3_chain.ainvoke({
                "offline_score": o_score,
                "offline_reason": offline_res.get("offline_reason") or "Không có nhận xét nền tảng.",
                "matching_score": m_score,
                "matching_reason": match_res.get("matching_reason") or "Không có lý do khớp cụ thể."
            }))
            
        summaries = await asyncio.gather(*summary_tasks)

        final_ranking = []
        for i, cv_id in enumerate(cv_ids):
            final_ranking.append({
                "cv_id": cv_id,
                "name": candidate_info[cv_id]["name"],
                "job_position": candidate_info[cv_id]["job_position"],
                "scores": {
                    "offline_score": db_data[cv_id]["offline_score"],
                    "matching_score": match_evals[i].get("matching_score") or 0.0,
                    "final_score": final_scores[i]
                },
                "reasons": {
                    "offline_reason": db_data[cv_id]["offline_reason"],
                    "matching_reason": match_evals[i].get("matching_reason") or "Không có lý do khớp cụ thể.",
                    "overall_conclusion": summaries[i].get("overall_conclusion") or "Không thể tổng hợp nhận xét."
                }
            })
            
        final_ranking.sort(key=lambda x: x["scores"]["final_score"], reverse=True)
        
        return {
            "status": "success",
            "query": request.query,
            "weights": {"offline": request.offline_weight, "matching": request.matching_weight},
            "data": final_ranking
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi Hệ Thống: {str(e)}")