import os
import json
import uuid
import shutil
import re
from dotenv import load_dotenv
from fastapi import APIRouter, UploadFile, File, Form, HTTPException,BackgroundTasks
from openai import AsyncOpenAI
from agent_base_score import calculate_base_score_bg
import opendataloader_pdf
import chromadb

router = APIRouter()
load_dotenv()

# Khởi tạo Client LLM (Local)
client = AsyncOpenAI(
    base_url=os.getenv("GROQ_API_BASE"), 
    api_key=os.getenv("GROQ_API_KEY")
)

# Khởi tạo VectorDB (Lưu ở thư mục local ./chroma_cv_db)
chroma_client = chromadb.PersistentClient(path="./chroma_cv_db")
collection = chroma_client.get_or_create_collection(name="cv_collection")

def extract_pure_text_from_json(json_data):
    """Lọc text thuần và bỏ số trang"""
    txt_lines = []
    for item in json_data.get("kids", []):
        if "content" in item and item["content"]:
            content = item["content"].strip()
            if content.isdigit() and len(content) <= 3:
                continue
            txt_lines.append(content)
            
        if item.get("type") == "list" and "list items" in item:
            for li in item["list items"]:
                if "content" in li and li["content"]:
                    txt_lines.append(li["content"].strip())
    return "\n".join(txt_lines)

async def extract_cv_profile(raw_text: str):
    """Agent: Dùng LLM trích xuất các tiêu chí quan trọng từ CV"""
    
    prompt = """Bạn là một chuyên gia nhân sự AI. Hãy trích xuất thông tin từ CV sau và trả về ĐÚNG định dạng JSON với các key sau (Tuyệt đối tuân thủ cấu trúc này):

1. "job_position": "Vị trí ứng tuyển hoặc chức danh chính (VD: Data Engineer). Tự suy luận dựa vào skills và experience nếu không ghi rõ bắt buộc phải có."
2. "total_experience_years": Tổng số năm kinh nghiệm làm việc, đọc phần work_experience theo thời gian (Nếu work_experience có thông tin thì ít nhất trả về 1,Chỉ trả về số nguyên, ví dụ: 3.).

# BẮT ĐẦU 5 TIÊU CHÍ LÕI:
3. "basic_information": { "name": "", "email": "", "phone": "", "address": "","date_of_birth": "YYYY-MM-DD", "status": "Completed" }
4. "self_evaluation": "Tóm tắt bản thân hoặc mục tiêu nghề nghiệp"
5. "skills_and_specialties": {
      "skills": ["Skill 1", "Skill 2"],
      "certifications": ["AWS Certified DevOps", "IELTS 7.5"] (Nếu không có thì để mảng rỗng [])
   }
6. "work_experience": [{"company": "", "position": "", "duration": "", "responsibility": ""}]
7. "education_background": [{"university": "", "degree": "", "field": "", "graduation_year": ""}]

CHỈ TRẢ VỀ JSON HỢP LỆ. KHÔNG BÌNH LUẬN GÌ THÊM.
CV Text:
""" + raw_text.strip()

    messages = [
        {"role": "system", "content": "You are a precise JSON data extractor. You must output valid JSON only."},
        {"role": "user", "content": prompt}
    ]

    response = await client.chat.completions.create(
        model=os.getenv("AGENT_UPLOAD_MODEL"), 
        messages=messages,
        temperature=0.0
    )
    
    raw_result = response.choices[0].message.content
    clean_text = re.sub(r'```json|```', '', raw_result).strip()
    return json.loads(clean_text)

@router.post("/api/v1/cv/index")
async def index_cv(
    file: UploadFile = File(...), 
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng PDF.")

    # 1. TỰ TẠO CV_ID TẠI ĐÂY (AI-Driven ID)
    cv_id = str(uuid.uuid4())

    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    
    pdf_path = os.path.join(temp_dir, f"{cv_id}.pdf")
    json_path = os.path.join(temp_dir, f"{cv_id}.json")
    
    try:
        # 2. Lưu file tạm với tên file chính là ID vừa tạo
        with open(pdf_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        print(f"DEBUG: Checking file at {pdf_path}, exists: {os.path.exists(pdf_path)}")
        # 3. Extract Text bằng opendataloader
        opendataloader_pdf.convert(
            input_path=[pdf_path],
            output_dir=temp_dir,
            format="json",
            hybrid="docling-fast",
            hybrid_url="http://cv_pdf_parser:5002"
        )
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        raw_text = extract_pure_text_from_json(data)

        # 4. Chạy Agent 1 (LLM Extractor) lấy dữ liệu cấu trúc chuẩn hóa
        structured_profile = await extract_cv_profile(raw_text)

        # 5. XỬ LÝ SEMANTIC CHUNKING VÀ LƯU VÀO VECTORDB
        
        # Bóc tách bằng cấp cao nhất an toàn
        highest_degree = "Unknown"
        edu_list = structured_profile.get("education_background", [])
        if edu_list and isinstance(edu_list, list) and len(edu_list) > 0:
            highest_degree = edu_list[0].get("degree", "Unknown")

        # Bóc tách skills và certifications an toàn từ object lồng nhau
        skills_obj = structured_profile.get("skills_and_specialties", {})
        skills_list = skills_obj.get("skills", []) if isinstance(skills_obj, dict) else []
        certs_list = skills_obj.get("certifications", []) if isinstance(skills_obj, dict) else []

        # Chuẩn bị bộ Metadata nền tảng (Áp dụng chung cho tất cả các chunk của CV này)
        base_metadata = {
            "cv_id": cv_id,
            "name": structured_profile.get("basic_information", {}).get("name", ""),
            "job_position": structured_profile.get("job_position", "Unknown"),
            "experience_years": structured_profile.get("total_experience_years", 0),
            "degree": highest_degree,
            "skills": ", ".join(skills_list),
            "certifications": ", ".join(certs_list),
            # Đóng gói nguyên bản cục cấu trúc 5 tiêu chí để Phase 2 gọi Evaluator chấm điểm thần tốc
            "full_profile_json": json.dumps(structured_profile, ensure_ascii=False)
        }
        
        chunks = []
        chunk_metadatas = []
        chunk_ids = []
        
        # --- Chunk 1: Định danh, Đánh giá bản thân & Kỹ năng/Chứng chỉ ---
        summary_text = structured_profile.get("self_evaluation", "")
        chunk_summary = (
            f"Vị trí chuyên môn: {base_metadata['job_position']}\n"
            f"Tóm tắt hồ sơ: {summary_text}\n"
            f"Kỹ năng: {base_metadata['skills']}\n"
            f"Chứng chỉ: {base_metadata['certifications']}"
        )
        chunks.append(chunk_summary)
        chunk_metadatas.append({**base_metadata, "chunk_type": "summary_skills"})
        chunk_ids.append(f"{cv_id}_summary")
        
        # --- Chunk 2: Lịch sử Kinh nghiệm làm việc ---
        work_exp_list = structured_profile.get("work_experience", [])
        if work_exp_list and isinstance(work_exp_list, list) and len(work_exp_list) > 0:
            exp_parts = []
            for exp in work_exp_list:
                comp = exp.get("company", "N/A")
                pos = exp.get("position", "N/A")
                dur = exp.get("duration", "N/A")
                resp = exp.get("responsibility", "")
                exp_parts.append(f"Công ty: {comp} | Vai trò: {pos} ({dur})\nMô tả công việc và trách nhiệm: {resp}")
            
            chunk_experience = "Hồ sơ kinh nghiệm làm việc chi tiết:\n" + "\n---\n".join(exp_parts)
            chunks.append(chunk_experience)
            chunk_metadatas.append({**base_metadata, "chunk_type": "experience"})
            chunk_ids.append(f"{cv_id}_exp")

        # --- Chunk 3: Lịch sử Học vấn ---
        if edu_list and isinstance(edu_list, list) and len(edu_list) > 0:
            edu_parts = []
            for edu in edu_list:
                uni = edu.get("university", "N/A")
                deg = edu.get("degree", "N/A")
                field = edu.get("field", "")
                grad = edu.get("graduation_year", "")
                edu_parts.append(f"Cơ sở đào tạo: {uni} | Bằng cấp: {deg} | Chuyên ngành: {field} | Năm tốt nghiệp: {grad}")
                
            chunk_education = "Hồ sơ nền tảng học vấn:\n" + "\n---\n".join(edu_parts)
            chunks.append(chunk_education)
            chunk_metadatas.append({**base_metadata, "chunk_type": "education"})
            chunk_ids.append(f"{cv_id}_edu")

        # Đẩy đồng loạt tập hợp chunk của CV này vào ChromaDB
        collection.add(
            documents=chunks,
            metadatas=chunk_metadatas,
            ids=chunk_ids
        )
        # Đẩy việc chấm điểm vào tiến trình ngầm, không bắt API phải chờ
        background_tasks.add_task(calculate_base_score_bg, cv_id, structured_profile)
        # 6. Trả kết quả về cho BE
        return {
            "status": "success",
            "cv_id": cv_id,  # BE lấy ID này để làm ID chính khóa trong PostgreSQL
            "message": "CV đã được trích xuất cấu trúc thành công và lưu kho dưới dạng Semantic Chunking.",
            "raw_text": raw_text,
            "data": structured_profile
        }

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="LLM trả về cấu trúc JSON không hợp lệ.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi hệ thống: {str(e)}")
    finally:
        # Cơ chế dọn dẹp file tạm an toàn
        file.file.close()
        if os.path.exists(pdf_path): os.remove(pdf_path)
        if os.path.exists(json_path): os.remove(json_path)