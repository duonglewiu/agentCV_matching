import json
import re
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from fastapi import APIRouter, HTTPException

# Lưu ý: Nhớ kiểm tra lại IP này xem có khớp với IP WSL hiện tại của bạn không nhé
# Khai báo router
router = APIRouter()

client = AsyncOpenAI(
    base_url="http://172.17.0.1:11434/v1",  # IP nội bộ bất khả chiến bại
    api_key="ollama"
)
class QueryRequest(BaseModel):
    text: str = Field(..., example="Tìm Data Engineer 2 năm kinh nghiệm biết Python và PySpark")

@router.post("/api/v1/extract")
async def extract_hr_query(request: QueryRequest):
    try:
        messages = [
            {
                "role": "system", 
                "content": """Bạn là một hệ thống AI chuyên trích xuất thông tin tuyển dụng IT. 
Nhiệm vụ của bạn là tìm ra chính xác các thông tin sau từ câu nói của người dùng:
1. 'JobPosition': Vị trí công việc đang tuyển (ví dụ: Dev, Tester, Data Engineer, Backend...). Nếu câu không đề cập vị trí cụ thể, bắt buộc trả về null.
2. 'Skills': Danh sách các kỹ năng (ngôn ngữ lập trình, công nghệ, framework...).
3. 'Experience': Yêu cầu về kinh nghiệm (số năm hoặc cấp độ).
Luôn luôn quét toàn bộ câu, không bỏ sót các từ khóa đơn lẻ.
CHỈ TRẢ VỀ JSON VỚI ĐÚNG 3 TRƯỜNG NÀY, KHÔNG CÓ BẤT KỲ VĂN BẢN NÀO KHÁC."""
            },
            # --- Bắt đầu phần Few-shot ---
            {
                "role": "user", 
                "content": "cần tuyển gấp 1 bạn dev biết code Python, ưu tiên 2 năm thực chiến"
            },
            {
                "role": "assistant", 
                "content": '{"JobPosition": "Dev", "Skills": ["Python"], "Experience": "2 năm"}'
            },
            {
                "role": "user", 
                "content": "tìm gấp ứng viên có 3 năm kinh nghiệm làm Java hoặc C++"
            },
            {
                # Ví dụ này dạy AI cách trả về null khi không có JobPosition để không làm hỏng DB Schema
                "role": "assistant", 
                "content": '{"JobPosition": null, "Skills": ["Java", "C++"], "Experience": "3 năm"}'
            },
            {
                "role": "user", 
                "content": "bên mình đang tìm Data Engineer nắm chắc PySpark và SQL, fresher cũng được"
            },
            {
                # Bổ sung thêm ví dụ đa dạng các vị trí chuyên sâu và cấp độ (fresher)
                "role": "assistant", 
                "content": '{"JobPosition": "Data Engineer", "Skills": ["PySpark", "SQL"], "Experience": "Fresher"}'
            },
            # --- Kết thúc phần ví dụ ---
            
            {
                "role": "user", 
                "content": f"{request.text}"
            }
        ]

        response = await client.chat.completions.create(
            model="qwen2.5:3b",
            messages=messages,
            temperature=0.0,  # Giữ ở mức 0 để đảm bảo output luôn tuân thủ strict JSON
        )
        
        raw_result = response.choices[0].message.content
        clean_text = re.sub(r'```json|```', '', raw_result).strip()
        
        extracted_data = json.loads(clean_text)
        return extracted_data
        
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Lỗi: Mô hình Local trả về chuỗi JSON không hợp lệ.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi kết nối Local AI: {str(e)}")