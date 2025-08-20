from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from backend.rag_service import handle_query, setup_system
import uvicorn
import time

app = FastAPI()

embedding, vector_db, router, reflection = setup_system()

class QueryRequest(BaseModel):
    query: str
    history: list


# @app.post("/chat-stream")
# def chat_stream_endpoint(request: QueryRequest):
#     def generate():
#         reply, route = handle_query(
#             request.query,
#             request.history,
#             embedding,
#             vector_db,
#             router,
#             # reranker,
#             reflection
#         )
#         # Gửi từng ký tự một
#         for char in reply:
#             yield char.encode("utf-8")
#             time.sleep(0.01)  # tốc độ 30ms/ ký tự
#     return StreamingResponse(generate(), media_type="text/plain")

@app.post("/chat-stream")
def chat_stream_endpoint(request: QueryRequest):
    def generate():
        for token in handle_query(
            request.query,
            request.history,
            embedding,
            vector_db,
            router,
            reflection
        ):
            yield token.encode("utf-8")
    return StreamingResponse(generate(), media_type="text/plain")

@app.get("/")
def test():
    return "hello"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
