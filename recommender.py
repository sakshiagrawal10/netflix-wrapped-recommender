# scripts/recommender.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def calculate_recommendations():
    print("Loading cleaned datasets for recommendation calculations...")
    df_movies = pd.read_csv("movies_metadata.csv")
    df_history = pd.read_csv("cleaned_viewing_history.csv")
    
    # Build text feature tags for TF-IDF matching
    df_movies["ContentFeatures"] = (
        df_movies["Genre"].str.replace(",", " ") + " " + df_movies["Description"]
    )
    
    print("Running TF-IDF Vectorizer...")
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df_movies["ContentFeatures"])
    
    # Compute the cosine similarity matrix
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # 1. Movie-to-Movie Recommendations
    print("Calculating movie similarities...")
    movie_recommendations = []
    for idx, row in df_movies.iterrows():
        source_id = row["MovieID"]
        source_title = row["Title"]
        
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:6]  # top 5 closest
        
        for rank, (target_idx, score) in enumerate(sim_scores):
            target_movie = df_movies.iloc[target_idx]
            movie_recommendations.append({
                "SourceMovieID": source_id,
                "SourceTitle": source_title,
                "TargetMovieID": target_movie["MovieID"],
                "TargetTitle": target_movie["Title"],
                "SimilarityScore": round(float(score), 4),
                "Rank": rank + 1
            })
            
    df_movie_to_movie = pd.DataFrame(movie_recommendations)
    df_movie_to_movie.to_csv("movie_recommendations.csv", index=False)
    print("Saved 'movie_recommendations.csv'")
    
    # 2. Personalized User Profile Recommendations
    print("Building personalized profile recommendation list...")
    highly_rated = df_history[df_history["UserRating"] >= 4]
    if len(highly_rated) == 0:
        highly_rated = df_history
        
    watched_movie_ids = set(df_history["MovieID"])
    watched_indices = df_movies[df_movies["MovieID"].isin(highly_rated["MovieID"])].index
    
    if len(watched_indices) > 0:
        user_profile = tfidf_matrix[watched_indices].mean(axis=0)
        user_profile_arr = np.asarray(user_profile)
        user_sim_scores = cosine_similarity(user_profile_arr, tfidf_matrix).flatten()
        
        df_movies_temp = df_movies.copy()
        df_movies_temp["UserSimilarity"] = user_sim_scores
        
        # Select unwatched movies
        df_rec_unwatched = df_movies_temp[~df_movies_temp["MovieID"].isin(watched_movie_ids)]
        df_personalized = df_rec_unwatched.sort_values(by="UserSimilarity", ascending=False).head(15)
        
        personalized_recs = []
        for rank, (_, row) in enumerate(df_personalized.iterrows()):
            personalized_recs.append({
                "Rank": rank + 1,
                "MovieID": row["MovieID"],
                "Title": row["Title"],
                "Genre": row["Genre"],
                "Director": row["Director"],
                "IMDBRating": row["IMDBRating"],
                "RecommendationScore": round(float(row["UserSimilarity"]), 4)
            })
            
        df_personalized_recs = pd.DataFrame(personalized_recs)
        df_personalized_recs.to_csv("personalized_recommendations.csv", index=False)
        print("Saved 'personalized_recommendations.csv'")
    else:
        print("No ratings high enough (4+) to make personalized profile recommendations.")

if __name__ == "__main__":
    calculate_recommendations()
