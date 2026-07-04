# 1. Tầng Base (Thay đổi cực hiếm)
FROM python:3.12-slim

# 2. Tầng môi trường hệ thống (Java - Thay đổi hiếm)
# Cập nhật để cài phiên bản Java 21 tương thích với Debian mới nhất
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-21-jre-headless \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 3. Tầng thư viện (Thay đổi chỉ khi bạn gõ thêm vào requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Tầng mã nguồn (Thay đổi liên tục - Tầng này mới là tầng dễ build lại)
COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]