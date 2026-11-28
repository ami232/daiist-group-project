import duckdb, time
t=time.time()
con=duckdb.connect(); con.execute("INSTALL httpfs; LOAD httpfs; SET threads=8;")
url="https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
con.execute(f"""
COPY (
 SELECT code, brands, brands_tags, product_name, categories_tags, food_groups_tags, nutriments,
        nutriscore_grade, nutriscore_score, images, stores, lang, unique_scans_n, completeness, countries_tags
 FROM read_parquet('{url}')
 WHERE list_contains(countries_tags, 'en:spain')
) TO 'training/work/spain.parquet' (FORMAT PARQUET)""")
print('rows', con.execute("select count(*) from 'training/work/spain.parquet'").fetchone(), round(time.time()-t))
