from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

class Reflection:
    def __init__(self, model_name="gpt-5-mini"):
        """
        model_name: tên model OpenAI muốn dùng
        """
        self.llm = ChatOpenAI(model=model_name)

    def rewrite(self, messages: List[Dict], current_query: str) -> str:
        """
        Viết lại current_query thành câu hỏi độc lập từ context.
        :param messages: Lịch sử chat (dạng [{'role': 'user'/'assistant', 'content': '...'}])
        :param current_query: Câu hỏi hiện tại từ người dùng
        :return: Câu hỏi đã viết lại
        """
        # Lấy 10 messages gần nhất không phải role = system
        chat_history = [msg for msg in messages if msg["role"] in ("user", "assistant")][-10:]

        history_text = ""
        for msg in chat_history:
            role = "Khách" if msg["role"] == "user" else "Bot"
            history_text += f"{role}: {msg['content']}\n"
        history_text += f"Khách: {current_query}\n"

        # Chuẩn bị messages cho LangChain
        messages = [
            SystemMessage(
                content="""Bạn là trợ lý viết lại câu hỏi.
                Với lịch sử trò chuyện và câu hỏi gần đây nhất của người dùng, hãy tạo một câu hỏi độc lập có thể hiểu được mà không cần lịch sử trò chuyện.
                Nếu câu hỏi gần đây nhất đã hoàn chỉnh, chỉ cần trả về câu hỏi không thay đổi. KHÔNG thêm bất kỳ chi tiết hoặc ràng buộc nào từ lịch sử trò chuyện trừ khi người dùng đề cập rõ ràng đến chúng (ví dụ: 'khoảng giá đó', 'những sản phẩm đó').
                Nếu câu hỏi không liên quan đến lịch sử, chỉ cần trả về câu hỏi không thay đổi. (ví dụ: "tên tôi là Minh", "thời tiết hôm nay thế nào")
                KHÔNG trả lời câu hỏi."""
            ),
            HumanMessage(content=history_text),
        ]

        response = self.llm.invoke(messages)
        rewritten = response.content.strip()
        print(f"🔁 Reflection: \"{rewritten}\"")
        return rewritten
