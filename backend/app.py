import streamlit as st
import pandas as pd
import os
import openai
from backend.domain.embeddings import Embeddings
from database.vector_db import VectorDB
from domain.router.route import Route
from domain.router.router import LLMRouter
from domain.router.samples import productsSample, chitchatSample, sqlSample
from backend.domain.reflection import Reflection
from backend.domain.rerank import Reranker
from dotenv import load_dotenv
import psycopg2
import json

load_dotenv()

# ----- Build thông tin sản phẩm -----
def build_combine_row(row):
    combine = f"Tên sản phẩm: {row['title']}\n"
    combine += f"Mô tả: {row['product_specs']}\n"
    combine += f"Giá: {row['current_price']}\n"
    combine += f"Ưu đãi: {row['product_promotion']}\n"
    combine += f"Màu sắc: {row['color_options']}\n"
    return combine

# ----- Khởi tạo session_state -----
def init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []  # lưu lịch sử thật (user / assistant)

# ----- Setup hệ thống -----
@st.cache_resource(show_spinner="🔄 Đang load dữ liệu...")
def setup():
    df = pd.read_csv("hoanghamobile.csv")
    df['information'] = df.apply(build_combine_row, axis=1)

    vector_db = VectorDB()
    embedding = Embeddings(model_name="text-embedding-3-small", type="openai")
    reranker = Reranker()

    routes = [
        Route(name="products1", samples=productsSample),
        Route(name="products2", samples=sqlSample),
        Route(name="chitchat", samples=chitchatSample)
    ]
    router = LLMRouter(routes, llm_client=openai)

    # Insert documents nếu chưa có
    for index, row in df.iterrows():
        title = row['title']
        if not vector_db.document_exists("products", {"title": title}):
            doc = row['information']
            embedding_vector = embedding.encode(doc)
            vector_db.insert_document(
                collection_name="products",
                document={
                    "title": title,
                    "embedding": embedding_vector,
                    "information": doc
                }
            )

    return embedding, vector_db, router, reranker

# ----- Xử lý query -----
def handle_query(query, embedding, vector_db, router, reranker):
    openai.api_key = os.getenv("OPENAI_API_KEY")
    reflection = Reflection(openai)

    # System prompt cố định
    system_prompt = """Bạn là một nhân viên tư vấn bán hàng chuyên nghiệp tại cửa hàng Nhật Minh Mobile. 
Xưng em và xưng khách hàng là anh/chị. Nhiệm vụ của bạn là trả lời các câu hỏi của khách hàng một cách rõ ràng, thân thiện và dựa hoàn toàn vào các thông tin sản phẩm được cung cấp bên dưới.
Chỉ sử dụng thông tin có trong dữ liệu. Không tự tạo ra thông tin nếu không được cung cấp.
Nếu không tìm thấy câu trả lời, hãy lịch sự trả lời rằng hiện tại bạn chưa có đủ thông tin để tư vấn chính xác.
Hãy ưu tiên ngắn gọn, dễ hiểu. Nếu khách hỏi gợi ý sản phẩm, hãy liệt kê một vài mẫu phù hợp và lý do tại sao nên chọn.
Luôn giữ thái độ lịch sự, chuyên nghiệp và hỗ trợ hết mình."""

    # Reflection để rewrite câu hỏi
    rewritten_query = reflection.rewrite(st.session_state.messages, query)

    # Định tuyến
    best_route = router.guide(rewritten_query)
    st.chat_message("assistant").markdown(f"**[Định tuyến]:** {best_route}")

    # Lấy context tùy route
    context = ""
    if best_route == "products1":
        query_embedding = embedding.encode(rewritten_query)
        results = vector_db.query("products", query_embedding, limit=7)
        passages = [result['information'] for result in results]
        scores, ranked_passages = reranker(rewritten_query, passages)
        context = "\n".join(ranked_passages[:5])

    elif best_route == "products2":
        try:
            conn = psycopg2.connect(
                dbname=os.getenv("PG_DB"),
                user=os.getenv("PG_USER"),
                password=os.getenv("PG_PW"),
                host=os.getenv("PG_HOST"),
                port=os.getenv("PG_PORT")
            )
            cur = conn.cursor()

            sql_prompt = f"""
            Bạn là chuyên gia SQL.
            Dựa trên yêu cầu của người dùng: "{rewritten_query}"
            Hãy viết câu lệnh SQL SELECT duy nhất để lấy dữ liệu từ bảng 'products2'.
            Chỉ được sử dụng các cột sau:
                title, brand, pin, screen_display, screen_size, camera, price_numeric, product_promotion, color_options
            Lưu ý:
            - Trường 'pin' và 'screen_size' là dạng TEXT, ví dụ: '1450 mah', '1.77 inch'.
            - Nếu cần so sánh số, hãy dùng:
                CAST(REGEXP_REPLACE(pin, '[^0-9.]', '', 'g') AS numeric)
                CAST(REGEXP_REPLACE(screen_size, '[^0-9.]', '', 'g') AS numeric)
            Không được dùng DELETE, UPDATE, INSERT, DROP hoặc bất kỳ thay đổi dữ liệu nào.
            Chỉ trả về câu lệnh SQL, không giải thích.
            """

            sql_resp = openai.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[{"role": "user", "content": sql_prompt}],
                temperature=0
            )
            sql_query = sql_resp.choices[0].message.content.strip()
            sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
            print(f"[Generated SQL] {sql_query}")

            cur.execute(sql_query)
            rows = cur.fetchall()
            col_names = [desc[0] for desc in cur.description]

            if rows:
                data_list = [dict(zip(col_names, row)) for row in rows]
                data_json = json.dumps(data_list, ensure_ascii=False, indent=2)
                context = data_json
            else:
                st.session_state.messages.append({"role": "assistant", "content": "Không tìm thấy kết quả phù hợp."})

            cur.close()
            conn.close()

        except Exception as e:
            st.session_state.messages.append({"role": "assistant", "content": f"Lỗi khi thực thi SQL: {e}"})

    # Xây messages tạm thời để gọi LLM
    system_content = system_prompt + (f"\nDữ liệu sản phẩm liên quan:\n{context}" if context else "")
    temp_messages = [{"role": "system", "content": system_content}]
    temp_messages.extend(st.session_state.messages)
    temp_messages.append({"role": "user", "content": rewritten_query})

    # Gọi OpenAI
    response_stream = openai.chat.completions.create(
        model="gpt-5-nano",
        messages=temp_messages,
        stream=True
    )

    assistant_reply = ""
    placeholder = st.empty()
    for chunk in response_stream:
        if chunk.choices and chunk.choices[0].delta.content:
            token = chunk.choices[0].delta.content
            assistant_reply += token
            placeholder.markdown(assistant_reply + "▌")
    placeholder.markdown(assistant_reply)

    # Lưu lịch sử thật
    st.session_state.messages.append({"role": "user", "content": query})
    st.session_state.messages.append({"role": "assistant", "content": assistant_reply})

# ================== UI ==================
st.set_page_config(page_title="Nhật Minh Mobile", page_icon="📱", layout="centered")
st.title("📞 Chatbot Tư vấn Nhật Minh Mobile")

init_session()
embedding, vector_db, router, reranker = setup()

# Hiển thị lịch sử chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Anh/chị muốn hỏi gì về sản phẩm?")
if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)
    handle_query(user_input, embedding, vector_db, router, reranker)
