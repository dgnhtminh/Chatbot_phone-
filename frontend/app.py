import streamlit as st
import requests
import time

st.set_page_config(page_title="Nhật Minh Mobile", page_icon="📱", layout="wide")

# Sidebar đẹp hơn
st.sidebar.markdown("## 💬 Chat Bot", unsafe_allow_html=True)
st.sidebar.markdown("<br>", unsafe_allow_html=True)

# Khởi tạo lịch sử chat nếu chưa có
if "history" not in st.session_state:
    st.session_state.history = []

# Nút New Chat nổi bật
if st.sidebar.button("🆕 New Chat"):
    st.session_state.history = []  # reset lịch sử chat

st.title("📞 Chat with Nhật Minh Mobile")

# Hiển thị lịch sử chat
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Nhập tin nhắn từ người dùng
user_input = st.chat_input("Anh/chị cần tư vấn gì?")
if user_input:
    # Lưu tin nhắn người dùng
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Khung chat trống để hiển thị phản hồi
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_reply = ""

        # Gọi API stream
        try:
            with requests.post(
                "http://localhost:8000/chat-stream",
                json={"query": user_input, "history": st.session_state.history},
                stream=True
            ) as r:
                for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
                    if chunk:
                        full_reply += chunk
                        message_placeholder.markdown(full_reply + "▌")  # con trỏ gõ
                        time.sleep(0.02)
        except requests.exceptions.RequestException as e:
            full_reply = "❌ Lỗi kết nối server: " + str(e)

        message_placeholder.markdown(full_reply)  # bỏ con trỏ khi xong

    # Lưu phản hồi vào lịch sử
    st.session_state.history.append({"role": "assistant", "content": full_reply})
