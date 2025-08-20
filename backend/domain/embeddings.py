from openai import OpenAI
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

load_dotenv()

class Embeddings:
    def __init__(self, model_name, type):
        self.model_name = model_name
        self.type = type
        if type == 'openai':
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif type == 'sentence_transformers':
            self.client = SentenceTransformer(model_name)
        elif type == 'gemini':
            genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
            # Không cần gán self.client, vì Gemini dùng hàm toàn cục

    def encode(self, doc):
        if self.type == 'openai':
            return self.client.embeddings.create(
                input=doc,
                model=self.model_name
            ).data[0].embedding

        elif self.type == 'sentence_transformers':
            return self.client.encode(doc)

        elif self.type == 'gemini':
            result = genai.embed_content(
                model=self.model_name,
                content=doc,
                task_type="retrieval_document"
            )
            return result['embedding']
