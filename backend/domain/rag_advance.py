from backend.domain.embeddings import Embeddings
from data.vector_db import VectorDB
from data.data_preprocessing import load_and_process_data
from backend.domain.router.route import Route
from backend.domain.router.router import LLMRouter
from backend.domain.router.samples import productsSample, chitchatSample, sqlSample
from backend.domain.reflection import Reflection
import openai
import os
from backend.domain.rerank import Reranker
import psycopg2
import json

def main():
    df = load_and_process_data()
    
    vector_db = VectorDB()
    # vector_db.client.delete_collection("products")  # bật chỉ lần đầu nếu cần
    embedding = Embeddings(model_name="text-embedding-3-small", type="openai")
    reranker = Reranker()
    routes = [
        Route(name="products1", samples=productsSample),
        Route(name="products2", samples=sqlSample),
        Route(name="chitchat", samples=chitchatSample)
    ]
    router = LLMRouter(routes)

    # Insert documents nếu chưa có
    inserted_count = 0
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
            inserted_count += 1
            print(f"Inserted document {index + 1}/{len(df)}: {title}")
    if inserted_count == 0:
        print("All documents already exist in the vector database, skipping insertion.")
    else:
        print(f"Inserted {inserted_count} new documents.")

    print("Hệ thống đã sẵn sàng. Bạn có thể hỏi về sản phẩm. Gõ 'quit' hoặc 'exit' để thoát.")

    # ----- system prompt và lịch sử (chỉ lưu user/assistant) -----
    system_prompt = """Bạn là một nhân viên tư vấn bán hàng chuyên nghiệp tại cửa hàng Nhật Minh Mobile. 
    Xưng em và xưng khách hàng là anh/chị. Nhiệm vụ của bạn là trả lời các câu hỏi của khách hàng một cách rõ ràng, 
    thân thiện và dựa hoàn toàn vào các thông tin sản phẩm được cung cấp bên dưới.
    Chỉ sử dụng thông tin có trong dữ liệu. Không tự tạo ra thông tin nếu không được cung cấp.
    Nếu không tìm thấy câu trả lời, hãy lịch sự trả lời rằng hiện tại bạn chưa có đủ thông tin để tư vấn chính xác.
    Hãy ưu tiên ngắn gọn, dễ hiểu. Nếu khách hỏi gợi ý sản phẩm, hãy liệt kê một vài mẫu phù hợp và lý do tại sao nên chọn.
    Luôn giữ thái độ lịch sự, chuyên nghiệp và hỗ trợ hết mình."""
    messages = []  # lưu lịch sử thật: các dict {"role": "user"/"assistant", "content": ...}

    # ----- setup OpenAI key + Reflection -----
    openai.api_key = os.getenv("OPENAI_API_KEY")
    reflection = Reflection()

    while True:
        query = input("Câu hỏi của bạn: ")
        if query.strip().lower() in ['quit', 'exit']:
            print("Tạm biệt anh/chị! Hẹn gặp lại")
            break

        # --- rewrite bằng Reflection (dùng lịch sử thật) ---
        rewritten_query = reflection.rewrite(messages, query)

        # --- phân loại route ---
        best_route = router.guide(rewritten_query)
        print(f"[Router] → Phân loại: {best_route}")

        # --- lấy context tùy route (context chỉ dùng tạm thời) ---
        context = ""
        if best_route == "products1":
            # RAG từ vector DB
            query_embedding = embedding.encode(rewritten_query)
            results = vector_db.query("products", query_embedding, limit=7)
            passages = [result['information'] for result in results]
            scores, ranked_passages = reranker(rewritten_query, passages)
            # giữ tối đa 5 passage liên quan
            context = "\n".join(ranked_passages[:5])

        elif best_route == "products2":
            # chạy SQL để lấy dữ liệu, gán context = json nếu có rows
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
                    # không tìm thấy kết quả -> context rỗng, nhưng thêm một assistant note vào lịch sử để ngăn LLM tưởng user đã gửi
                    messages.append({"role": "assistant", "content": "Không tìm thấy kết quả phù hợp trong cơ sở dữ liệu."})
                    # ta sẽ tiếp tục vòng gọi LLM (LLM sẽ thấy thông báo này trong lịch sử)
                cur.close()
                conn.close()

            except Exception as e:
                # lưu assistant error message (không dùng role user để tránh nhiễu)
                err_msg = f"Lỗi khi thực thi SQL: {e}"
                messages.append({"role": "assistant", "content": err_msg})
                # context để trống để LLM không nhận dữ liệu sai

        else:
            # chitchat hoặc không cần context -> không cần làm gì, để context = ""
            pass

        # --- xây temp_messages (system prompt cố định + context tạm thời + lịch sử thật) ---
        system_content = system_prompt + (f"\nDữ liệu sản phẩm liên quan:\n{context}" if context else "")
        temp_messages = [{"role": "system", "content": system_content}]
        temp_messages.extend(messages)  # lịch sử thật (user/assistant)
        # user hiện tại bằng rewritten_query (để LLM nhận câu hỏi độc lập)
        temp_messages.append({"role": "user", "content": rewritten_query})

        # --- Gọi LLM bằng openai client, dùng temp_messages ---
        response = openai.chat.completions.create(
            model="gpt-5-nano",
            messages=temp_messages
        )

        reply = response.choices[0].message.content.strip()
        print("Trả lời: ", reply)
        print("-" * 80)

        # --- Lưu lịch sử thật: lưu câu hỏi gốc (query) + trả lời ---
        messages.append({"role": "user", "content": query})
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
