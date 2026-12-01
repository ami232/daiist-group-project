import duckdb, pandas as pd, numpy as np, re
con=duckdb.connect()
df=con.execute("""
select code, brands, brands_tags, product_name, categories_tags, nutriments, nutriscore_grade grade,
       nutriscore_score score, images, lang, coalesce(unique_scans_n,0) scans, completeness
from 'training/work/spain.parquet' where nutriscore_grade in ('a','b','c','d','e')""").fetchdf()
print(len(df))
NUT={'energy-kcal':'energy_kcal','fat':'fat','saturated-fat':'saturated_fat','carbohydrates':'carbohydrates',
     'sugars':'sugars','fiber':'fiber','proteins':'proteins','salt':'salt','fruits-vegetables-legumes':'fvl_pct'}
def nut(lst):
    out={v:np.nan for v in NUT.values()}
    if lst is None or not hasattr(lst, "__iter__"): return out
    for d in lst:
        k=d['name']
        if k in NUT and d['100g'] is not None: out[NUT[k]]=d['100g']
    return out
n=pd.DataFrame([nut(x) for x in df.nutriments]); df=pd.concat([df.drop(columns='nutriments').reset_index(drop=True),n],axis=1)
GROUPS=[('beverages',['en:beverages']),
 ('salty_snacks',['en:salty-snacks','en:appetizers','en:crisps','en:chips','en:popcorn','en:crackers']),
 ('biscuits_cakes',['en:biscuits-and-cakes','en:biscuits','en:cakes','en:pastries','en:viennoiseries']),
 ('chocolate_sweets',['en:confectioneries','en:chocolates','en:candies','en:cocoa-and-its-products']),
 ('cheese',['en:cheeses']),
 ('dairy_desserts',['en:yogurts','en:dairy-desserts','en:fermented-milk-products']),
 ('breakfast_cereals',['en:breakfast-cereals','en:cereal-bars']),
 ('nuts',['en:nuts-and-their-products','en:nuts']),('fats_oils',['en:fats'])]
def grp(c):
    c=set(c) if hasattr(c, "__iter__") else set()
    if 'en:alcoholic-beverages' in c: return 'alcohol'
    for g,tags in GROUPS:
        if c & set(tags): return g
    return 'other'
df['group']=df.categories_tags.map(grp)
def name(lst):
    if lst is None or not hasattr(lst, "__iter__"): return None
    d={x['lang']:x['text'] for x in lst if x['text']}
    return d.get('es') or d.get('main') or next(iter(d.values()),None)
df['name']=df.product_name.map(name)
df['brand']=df.brands.fillna('').str.split(',').str[0].str.strip()
OWN={'hacendado','bonarea','carrefour','auchan','alcampo','eroski','el-corte-ingles','dia','consum','mercadona','spar','alipende',
     'bonpreu','eliges','lidl','aldi','hiper-dino','alteza','carrefour-bio','milbona','snack-day','crownfield','belbake','deluxe',
     'carrefour-classic','carrefour-sensation','dia-%','gadis','froiz','condis','caprabo','simply','auchan-bio','eroski-basic','covirán','coviran','ifa-eliges'}
df['own_brand']=df.brands_tags.map(lambda b: any(x.split(':')[-1].lower() in OWN for x in (b if hasattr(b, "__iter__") else [])))
def imgkey(lst):
    if lst is None or not hasattr(lst, "__iter__"): return None
    ks={x['key']:x['rev'] for x in lst}
    for k in ['nutrition_es','nutrition_ca','nutrition_en','nutrition_fr','nutrition_pt','nutrition_de','nutrition_it']:
        if k in ks: return f"{k}.{ks[k]}"
    return None
def frontkey(lst):
    if lst is None or not hasattr(lst, "__iter__"): return None
    ks={x['key']:x['rev'] for x in lst}
    for k in ['front_es','front_ca','front_en','front_fr','front_pt','front_de','front_it']:
        if k in ks: return f"{k}.{ks[k]}"
    return None
df['nutrition_img']=df.images.map(imgkey); df['front_img']=df.images.map(frontkey)
df=df.drop(columns=['images','product_name','brands_tags','categories_tags'])
df.to_parquet('training/work/graded.parquet')
print(df.group.value_counts()); print(df[['energy_kcal','fiber','fvl_pct']].notna().mean()); print(df.own_brand.mean(), df.nutrition_img.notna().mean(), df.front_img.notna().mean())
