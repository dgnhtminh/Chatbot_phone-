import pandas as pd

def build_combine_row(row):
    return (
        f"Tên sản phẩm: {row['title']}\n"
        f"Mô tả: {row['product_specs']}\n"
        f"Giá: {row['current_price']}\n"
        f"Ưu đãi: {row['product_promotion']}\n"
        f"Màu sắc: {row['color_options']}\n"
    )

def load_and_process_data():
    df = pd.read_csv("data/hoanghamobile.csv")
    df['information'] = df.apply(build_combine_row, axis=1)
    return df
