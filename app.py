from flask import Flask, render_template, request
import pandas as pd
import ast
import requests

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

API_KEY = "c70f4f4da8495569c9645d90767de5f7"

# Load dataset
movies = pd.read_csv("dataset/tmdb_5000_movies.csv")

# Select useful columns
movies = movies[['id', 'title', 'overview', 'genres', 'keywords']]

# Remove missing data
movies.dropna(inplace=True)

# Convert function
def convert(text):
    list = []

    for i in ast.literal_eval(text):
        list.append(i['name'])

    return list

# Clean columns
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

# Overview split
movies['overview'] = movies['overview'].apply(lambda x: x.split())

# Create tags
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords']

# Convert list to string
movies['tags'] = movies['tags'].apply(lambda x: " ".join(x))

# Final dataframe
new_df = movies[['id', 'title', 'tags']]

new_df = new_df.head(1000)

# Vectorization
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

# Similarity
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie):

    movie = movie.lower()

    matched_movies = new_df[new_df['title'].str.lower() == movie]

    if matched_movies.empty:

        return [], []

    movie_index = matched_movies.index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    recommended_posters = []

    for i in movies_list:

        movie_id = new_df.iloc[i[0]].id

        recommended_movies.append(new_df.iloc[i[0]].title)

        recommended_posters.append(fetch_poster(movie_id))

    return recommended_movies, recommended_posters

def fetch_poster(movie_id):

    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"

    response = requests.get(url)

    data = response.json()

    print(data)   # DEBUG

    poster_path = data.get('poster_path')

    if poster_path:

        full_path = "https://image.tmdb.org/t/p/w500/" + poster_path

        return full_path

    else:

        return "https://via.placeholder.com/200x300?text=No+Poster"


@app.route('/', methods=['GET', 'POST'])
def home():

    recommendations = []
    posters = []

    if request.method == 'POST':

        movie = request.form['movie']

        recommendations, posters = recommend(movie)

    return render_template(
        'index.html',
        movies=new_df['title'].values,
        recommendations=recommendations,
        posters=posters
    )

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)