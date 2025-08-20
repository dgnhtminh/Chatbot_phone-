import os
import json
import time

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

from backend.domain.embeddings import Embeddings
from data.vector_db import VectorDB
from data.data_preprocessing import load_and_process_data
from backend.domain.conn_postgre import get_connection, close_connection
from backend.domain.router.route import Route
from backend.domain.router.router import LLMRouter
from backend.domain.router.samples import productsSample, chitchatSample, sqlSample
from backend.domain.reflection import Reflection
from backend.domain.rerank import Reranker

from backend.logger import logger

def setup_system():
    df = load_and_process_data()

    vector_db = VectorDB()
    embedding = Embeddings(model_name="text-embedding-3-small", type="openai")
    # reranker = Reranker()
    reflection = Reflection()

    routes = [
        Route(name="products1", samples=productsSample),
        Route(name="products2", samples=sqlSample),
        Route(name="chitchat", samples=chitchatSample)
    ]
    router = LLMRouter(routes)

    # Insert documents nếu chưa có
    for _, row in df.iterrows():
        if not vector_db.document_exists("products", {"title": row['title']}):
            emb = embedding.encode(row['information'])
            vector_db.insert_document("products", {
                "title": row['title'],
                "embedding": emb,
                "information": row['information']
            })

    return embedding, vector_db, router, reflection #reranker, reflection


def handle_query(query, history, embedding, vector_db, router, reflection):
    system_prompt = """Bạn là một nhân viên tư vấn bán hàng chuyên nghiệp tại cửa hàng Nhật Minh Mobile. 
    Xưng em và xưng khách hàng là anh/chị. Nhiệm vụ của bạn là trả lời các câu hỏi của khách hàng một cách rõ ràng, thân thiện và dựa hoàn toàn vào các thông tin sản phẩm được cung cấp bên dưới.
    Chỉ sử dụng thông tin có trong dữ liệu. Không tự tạo ra thông tin nếu không được cung cấp.
    Nếu không tìm thấy câu trả lời, hãy lịch sự trả lời rằng hiện tại bạn chưa có đủ thông tin để tư vấn chính xác.
    Hãy ưu tiên ngắn gọn, dễ hiểu. Nếu khách hỏi gợi ý sản phẩm, hãy liệt kê một vài mẫu phù hợp và lý do tại sao nên chọn.
    Luôn giữ thái độ lịch sự, chuyên nghiệp và hỗ trợ hết mình."""

    # --- Reflection ---
    start = time.perf_counter()
    rewritten_query = reflection.rewrite(history, query)
    logger.info(f"[Reflection] Rewritten query: {rewritten_query}")
    logger.info(f"[Reflection] Took {time.perf_counter() - start:.2f}s")

    # --- Router ---
    start = time.perf_counter()
    best_route = router.guide(rewritten_query)
    logger.info(f"[Router] Route selected: {best_route}")
    logger.info(f"[Router] Took {time.perf_counter() - start:.2f}s")

    context = ""
    if best_route == "products1":
        start = time.perf_counter()
        query_embedding = embedding.encode(rewritten_query)
        results = vector_db.query("products", query_embedding, limit=5)
        # passages = [r['information'] for r in results]
        # _, ranked = reranker(rewritten_query, passages)
        # context = "\n".join(ranked[:5])
        for result in results:
            context += f"{result['information']}\n"
        # logger.info(f"[Retrieval+Rerank] Retrieved {len(passages)} docs, used top {len(ranked[:5])}")
        logger.info(f"[Retrieval] Took {time.perf_counter() - start:.2f}s")

    elif best_route == "products2":
        start = time.perf_counter()
        conn, cur = get_connection()

        sql_prompt = ChatPromptTemplate.from_template("""
            Bạn là chuyên gia SQL.
            Dựa trên yêu cầu của người dùng: "{question}"
            Hãy viết câu lệnh SQL SELECT duy nhất để lấy dữ liệu từ bảng 'products2'.
            Chỉ được sử dụng các cột sau:
                title, brand, pin, screen_display, screen_size, camera, price_numeric, product_promotion, color_options
            Lưu ý:
            - Khi khách hỏi về Iphone thì lưu ý là thương hiệu của iphone là Apple (brand = 'Apple').
            - Trường 'pin' và 'screen_size' là dạng TEXT, ví dụ: '1450 mah', '1.77 inch'.
            - Riêng trường price_numeric là dạng BIGINT.
            - Nếu cần so sánh số, hãy dùng:
                CAST(REGEXP_REPLACE(pin, '[^0-9.]', '', 'g') AS numeric)
                CAST(REGEXP_REPLACE(screen_size, '[^0-9.]', '', 'g') AS numeric)
            Không được dùng DELETE, UPDATE, INSERT, DROP hoặc bất kỳ thay đổi dữ liệu nào.
            Chỉ trả về câu lệnh SQL, không giải thích.
        """)
        sql_chain = sql_prompt | ChatOpenAI(model="gpt-4.1-nano", temperature=0) | StrOutputParser()
        sql_query = sql_chain.invoke({"question": rewritten_query}).strip()
        logger.info(f"[SQL] Generated query: {sql_query}")
        
        cur.execute(sql_query)
        rows = cur.fetchall()
        col_names = [desc[0] for desc in cur.description]
        data_list = [dict(zip(col_names, row)) for row in rows]
        context = json.dumps(data_list, ensure_ascii=False, indent=2)
        
        close_connection(conn, cur)
        logger.info(f"[SQL] Returned {len(rows)} rows")
        logger.info(f"[SQL] Took {time.perf_counter() - start:.2f}s")

    # --- Final LLM Generation ---
    start = time.perf_counter()
    safe_context = context.replace("{", "{{").replace("}", "}}")
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt + (f"\n{safe_context}" if context else "")),
        MessagesPlaceholder("history"),
        ("user", "{query}")
    ])
    # final_chain = final_prompt | ChatOpenAI(model="gpt-5-nano") | StrOutputParser()
    # reply = final_chain.invoke({"history": history, "query": rewritten_query})
    llm = ChatOpenAI(model="gpt-5-nano", streaming=True, temperature=0)
     # Dùng .stream để yield token
    for chunk in llm.stream(final_prompt.format_messages(
        history=history,
        query=rewritten_query
    )):
        if chunk.content:
            yield chunk.content
    logger.info(f"[LLM] Took {time.perf_counter() - start:.2f}s")
    # return reply, best_route
