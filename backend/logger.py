import logging
import os

# Tạo thư mục logs nếu chưa có
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),  # log ra console
        logging.FileHandler(os.path.join(LOG_DIR, "chatbot_pipeline.log"), mode="w", encoding="utf-8")
    ]
)

# Export logger để file khác dùng
logger = logging.getLogger("chatbot")
