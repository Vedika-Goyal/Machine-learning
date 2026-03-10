import ast
import numpy as np
import pandas as pd

# Read files
movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')

# Merge on title
movies = movies.merge(credits, on='title')

# Keep only the needed columns and make an independent copy to avoid SettingWithCopyWarning
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']].copy()

# Quick checks
print("Initial shape:", movies.shape)
print(movies.isnull().sum())

# Drop missing
movies.dropna(inplace=True)
print("After dropna shape:", movies.shape)

# Duplicates
print("Duplicated rows:", movies.duplicated().sum())

# helper: safe ast literal eval (works if obj already a list)
def safe_literal_eval(obj):
    if isinstance(obj, list):
        return obj
    try:
        return ast.literal_eval(obj)
    except Exception:
        return []

# convert for genres/keywords: return list of names
def convert(obj):
    l = []
    for i in safe_literal_eval(obj):
        if isinstance(i, dict) and 'name' in i:
            l.append(i['name'])
    return l

# convert cast: take top 3 cast names
def convert_cast_top3(obj):
    l = []
    for i, item in enumerate(safe_literal_eval(obj)):
        if i >= 3:
            break
        if isinstance(item, dict) and 'name' in item:
            l.append(item['name'])
    return l

# fetch director from crew
def fetch_director(obj):
    for item in safe_literal_eval(obj):
        if isinstance(item, dict) and item.get('job') == 'Director':
            return [item.get('name')]
    return []

# Apply conversions
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(convert_cast_top3)
movies['crew'] = movies['crew'].apply(fetch_director)

# Overview -> list of words
movies['overview'] = movies['overview'].apply(lambda x: str(x).split())

# Remove spaces in multi-word tags (so "Sam Worthington" -> "SamWorthington")
movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['cast'] = movies['cast'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['crew'] = movies['crew'].apply(lambda x: [i.replace(" ", "") for i in x])

# Create tags column (list)
movies['tags'] = movies['overview'] + movies['keywords'] + movies['cast'] + movies['crew']

# Build final DataFrame with tags as a single lowercase string
new_df = movies[['movie_id', 'title', 'tags']].copy()
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))          # join list -> string
new_df['tags'] = new_df['tags'].str.lower()                          # lowercase safely

# Show results
print("\nFinal sample:")
print(new_df.head())

# Optionally save
# new_df.to_csv('movies_tags.csv', index=False)
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=5000,stop_words='english')
vectors=cv.fit_transform(new_df['tags']).toarray()
import nltk
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()
def stem(text):
    y=[]
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)    
new_df['tags']=new_df['tags'].apply(stem)
from sklearn.metrics.pairwise import cosine_similarity
similarity=cosine_similarity(vectors)
def recommend(movie):
    movie_index=new_df[new_df['title']==movie].index[0]
    distances=similarity[movie_index]
    movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
    for i in movies_list:
        print(new_df.iloc[i[0]]['title'])

    return 
