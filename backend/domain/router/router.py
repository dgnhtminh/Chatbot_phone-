from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

class LLMRouter():
    def __init__(self, routes, model_name="gpt-5-mini"):
        self.routes = routes
        self.llm = ChatOpenAI(model_name=model_name)

    def guide(self, query):
        routes_text = {r.name: r.samples[:3] for r in self.routes}

        messages = [
            SystemMessage(content="Bạn là bộ phân loại câu hỏi."),
            HumanMessage(content=f"""
            Các route hiện có: {routes_text}

            Câu hỏi: "{query}"

            Chỉ trả về tên route phù hợp nhất, ví dụ: products1 hoặc products2 hoặc chitchat.
            """)
        ]
        response = self.llm.invoke(messages)
        return response.content.strip()