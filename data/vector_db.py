from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models
from dotenv import load_dotenv
import os

load_dotenv()

class VectorDB:
    def __init__(self):
        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY")
        )
    
    def ensure_collection_exists(self, collection_name: str):
        if not self.client.collection_exists(collection_name=collection_name):
            print(f"[Info] Collection '{collection_name}' not found. Creating it...")
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=1536, # Assuming the vector size is 1536, adjust as necessary
                    distance=qdrant_models.Distance.COSINE
                )
            )

            # Create index for title field to enable filtering
            print(f"[Info] Creating index for 'title' field...")
            self.client.create_payload_index(
                collection_name=collection_name,
                field_name="title",
                field_schema=qdrant_models.PayloadSchemaType.KEYWORD
            )
            return True
        return False
    
    def insert_document(self, collection_name, document: dict):
        self.ensure_collection_exists(collection_name)

        # Insert the document as a point
        self.client.upsert(
            collection_name=collection_name,
            points=[
                {
                    "id": hash(document["title"]) % (2**63), # Generate unique ID from title
                    "vector": document["embedding"],
                    "payload": {
                        "title": document["title"],
                        "information": document["information"]
                    }
                }
            ]
        )

    def query(self, collection_name: str, query_vector: list, limit: int = 5):
        if not self.client.collection_exists(collection_name=collection_name):
            print(f"Collection '{collection_name}' doesn't exists for querying")
            return []
        
        results = self.client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit
        )
        
        formatted_results = []
        for result in results:
            formatted_results.append({
                "title": result.payload["title"],
                "information": result.payload["information"],
                "score": result.score
            })
        return formatted_results
    
    def document_exists(self, collection_name, filter_query: dict) -> bool:
        """
        Kiểm tra xem document có tồn tại không, dựa vào title.
        Dùng count thay vì scroll để tránh duyệt hết collection.
        """
        if not self.client.collection_exists(collection_name=collection_name):
            print(f"[Info] Collection '{collection_name}' doesn't exist yet")
            return False
        
        try:
            count_result = self.client.count(
                collection_name=collection_name,
                count_filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="title",
                            match=qdrant_models.MatchValue(value=filter_query["title"])
                        )
                    ]
                ),
                exact=False
            )
            return count_result.count > 0
        except Exception as e:
            print(f"Error checking document existence in Qdrant: {e}")
            return False