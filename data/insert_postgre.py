import psycopg2
import pandas as pd
import re
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=".env")

# Kết nối OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Hàm convert giá từ chuỗi sang số
def parse_price(price_str):
    if not price_str or pd.isna(price_str):
        return None
    clean = re.sub(r"[^\d]", "", str(price_str))
    return int(clean) if clean else None

# Hàm gọi LLM để bổ sung và tách dữ liệu
def fix_with_llm(row):
    prompt = f"""
    Bạn là nhân viên nhập liệu sản phẩm điện thoại. 
    Dữ liệu có thể thiếu, bạn cần bổ sung theo quy tắc sau:

    1. Xác định 'brand' từ 'title': 
        - Brand là tên hãng sản xuất điện thoại (ví dụ: Apple, Samsung, Xiaomi, Redmi, Realme, Oppo, Vivo,...).
    2. Từ 'product_specs', hãy tách ra:
        - pin (ví dụ: "3500 mAh") nếu thiếu -> "3500 mAh"
        - screen_display (ví dụ: "IPS LCD") nếu thiếu -> "Amoled"
        - screen_size (ví dụ: "6.56 inch") nếu thiếu -> "5.5 inch"
        - camera (ví dụ: "Chính 50 MP & Phụ 8 MP") nếu thiếu -> "Chính 50 MP & Phụ 8 MP"
    3. Nếu 'current_price' thiếu -> "5,699,000 ₫"
    4. Nếu 'product_promotion' thiếu -> "- Giảm 15% tối đa 500k khi mở thẻ tín dụng TPBank EVO<br>"
    5. Nếu 'color_options' trống hoặc [] -> ['Màu Đen', 'Đỏ', 'Xanh', 'Màu Vàng']

    Trả về JSON:
    {{
        "title": "...",
        "brand": "...",
        "pin": "...",
        "screen_display": "...",
        "screen_size": "...",
        "camera": "...",
        "current_price": "...",
        "product_promotion": "...",
        "color_options": "..."
    }}

    Thông tin gốc:
    title: {row['title']}
    product_specs: {row['product_specs']}
    current_price: {row['current_price']}
    product_promotion: {row['product_promotion']}
    color_options: {row['color_options']}
    """
    resp = client.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    try:
        fixed = json.loads(resp.choices[0].message.content)
        fixed["price_numeric"] = parse_price(fixed.get("current_price"))
        return fixed
    except:
        return None

# Đọc file CSV
df = pd.read_csv("hoanghamobile.csv")

# Danh sách để lưu dữ liệu đã xử lý
fixed_rows = []

# Vòng lặp qua từng dòng
for idx, row in df.iterrows():
    fixed = fix_with_llm(row)
    if fixed:
        fixed_rows.append(fixed)

# Kết nối tới PostgreSQL
conn = psycopg2.connect(
    dbname=os.getenv("PG_DB"),
    user=os.getenv("PG_USER"),
    password=os.getenv("PG_PW"),
    host=os.getenv("PG_HOST"),
    port=os.getenv("PG_PORT")
)
cur = conn.cursor()

# Insert dữ liệu vào bảng mới
for row in fixed_rows:
    cur.execute("""
        INSERT INTO products2 (
            title,
            brand,
            pin,
            screen_display,
            screen_size,
            camera,
            price_numeric,
            product_promotion,
            color_options
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        row["title"],
        row["brand"],
        row["pin"],
        row["screen_display"],
        row["screen_size"],
        row["camera"],
        row["price_numeric"],
        row["product_promotion"],
        row["color_options"]
    ))

conn.commit()
cur.close()
conn.close()

print("✅ Đã xử lý dữ liệu bằng LLM và insert vào bảng products2")
