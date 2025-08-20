import os
import psycopg2
from psycopg2 import sql

def get_connection():
    """
    Tạo kết nối tới PostgreSQL, trả về conn, cur
    """
    conn = psycopg2.connect(
        dbname=os.getenv("PG_DB"),
        user=os.getenv("PG_USER"),
        password=os.getenv("PG_PW"),
        host=os.getenv("PG_HOST"),
        port=os.getenv("PG_PORT")
    )
    cur = conn.cursor()
    return conn, cur

def close_connection(conn, cur):
    """
    Đóng cursor và connection
    """
    cur.close()
    conn.close()
