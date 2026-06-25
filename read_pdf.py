import json

# Tên file JSON đầu vào và file TXT đầu ra
input_file = 'file3.json'
output_file = 'cv_text.txt'

def extract_pure_text(json_data):
    txt_lines = []
    
    # Duyệt qua các thành phần (kids) trong file JSON
    for item in json_data.get("kids", []):
        
        # 1. Lấy text từ các thẻ Heading hoặc Paragraph
        if "content" in item and item["content"]:
            content = item["content"].strip()
            
            # ĐIỀU KIỆN LỌC SỐ TRANG: 
            # Nếu đoạn text chỉ chứa số và rất ngắn (dưới 3 ký tự) thì bỏ qua
            if content.isdigit() and len(content) <= 3:
                continue
                
            txt_lines.append(content)
            
        # 2. Xử lý riêng cho các danh sách (List)
        if item.get("type") == "list" and "list items" in item:
            for li in item["list items"]:
                if "content" in li and li["content"]:
                    li_content = li["content"].strip()
                    txt_lines.append(li_content)
                    
    # Nối các đoạn text lại với nhau, mỗi đoạn xuống dòng
    return "\n".join(txt_lines)

# --- CHẠY CHƯƠNG TRÌNH ---
try:
    # Đọc dữ liệu từ file JSON
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Chạy hàm trích xuất và lọc
    final_text = extract_pure_text(data)

    # Lưu kết quả ra file .txt mới
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(final_text)
        
    print(f"Hoàn tất! Đã trích xuất và lưu văn bản (không chứa số trang) vào file: {output_file}")

except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy file '{input_file}'. Hãy chắc chắn file đang nằm cùng thư mục với script này.")
except Exception as e:
    print(f"Đã xảy ra lỗi: {e}")