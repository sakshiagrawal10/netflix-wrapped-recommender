
import os
import random
import datetime
import pandas as pd
import numpy as np

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

def load_and_clean_catalog():
    """
    Loads netflix_titles.csv, filters for movies, and cleans the columns.
    """
    raw_csv_path = "netflix_titles.csv"
    
    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(
            f"Could not find '{raw_csv_path}' in the workspace directory. "
            "Please download the 'Netflix Movies and TV Shows' dataset from Kaggle, "
            "rename the CSV to 'netflix_titles.csv', and place it in your main project folder."
        )
        
    print("Loading netflix_titles.csv...")
    df_raw = pd.read_csv(raw_csv_path)
    
    # Filter for Movies only (exclude TV Shows)
    df_movies = df_raw[df_raw["type"] == "Movie"].copy()
    
    print(f"Found {len(df_movies)} movies. Cleaning columns...")
    
    # Generate a numeric MovieID
    df_movies["MovieID"] = range(1, len(df_movies) + 1)
    
    # Extract numerical minutes from duration (e.g. "90 min" -> 90)
    df_movies["Runtime"] = df_movies["duration"].str.extract(r'(\d+)').astype(float)
    df_movies["Runtime"] = df_movies["Runtime"].fillna(100).astype(int) # Fallback to 100 mins if null
    
    # Fill empty text columns
    df_movies["director"] = df_movies["director"].fillna("Unknown Director")
    df_movies["cast"] = df_movies["cast"].fillna("Unknown Cast")
    df_movies["description"] = df_movies["description"].fillna("No description available.")
    
    # Clean newlines and carriage returns from text columns to prevent Power BI CSV parser errors (which create duplicate Nulls)
    text_cols = ["title", "listed_in", "director", "cast", "description"]
    for col in text_cols:
        df_movies[col] = df_movies[col].astype(str).str.replace(r'\r\n|\r|\n', ' ', regex=True).str.strip()
        
    # Generate realistic IMDb ratings for the dashboard (not present in raw Netflix data)
    df_movies["IMDBRating"] = np.round(np.random.uniform(5.5, 9.1, size=len(df_movies)), 1)
    
    # Rename columns to standard clean formats
    df_movies = df_movies.rename(columns={
        "title": "Title",
        "listed_in": "Genre",
        "director": "Director",
        "cast": "Cast",
        "release_year": "ReleaseYear",
        "description": "Description"
    })
    
    # Select clean columns
    clean_columns = ["MovieID", "Title", "Genre", "Director", "Cast", "ReleaseYear", "IMDBRating", "Runtime", "Description"]
    df_movies_clean = df_movies[clean_columns]
    
    return df_movies_clean

def generate_viewing_history(df_movies, num_records=1000):
    """
    Simulates a user's viewing history by choosing real movie titles from the catalog.
    Weights are assigned to create a clear preference profile (e.g. likes Dramas/Sci-Fi).
    """
    print(f"Simulating viewing history with {num_records} watch records...")
    history = []
    start_date = datetime.datetime(2024, 1, 1, 10, 0, 0)
    
    # Distribute timestamps chronologically (some close together to simulate bingeing)
    current_time = start_date
    dates = []
    for _ in range(num_records):
        # Weighted gap: 85% normal watch gaps (12 to 72 hours), 15% binge watch gaps (1 to 3 hours)
        if random.random() < 0.15:
            gap_hours = random.randint(1, 3)
        else:
            gap_hours = random.randint(12, 72)
            
        current_time += datetime.timedelta(hours=gap_hours, minutes=random.randint(0, 59))
        dates.append(current_time)
        
    # Calculate movie selection weights based on genre preferences
    weights = []
    for _, row in df_movies.iterrows():
        weight = 1.0
        genres = row["Genre"].lower()
        
        # User preference profile: Likes 'dramas', 'action', and 'sci-fi'
        if "dramas" in genres:
            weight += 2.5
        if "action" in genres or "sci-fi" in genres:
            weight += 2.0
        if "comedies" in genres:
            weight += 0.5
        if "horror" in genres:
            weight *= 0.1 # rarely watches horror
            
        # Boost movies with higher IMDb ratings
        weight *= (row["IMDBRating"] / 5.0)
        weights.append(weight)
        
    weights = np.array(weights)
    weights /= weights.sum()
    
    # Select movies using our user preference weights
    selected_indices = np.random.choice(len(df_movies), size=num_records, p=weights)
    
    devices = ["Smart TV", "Laptop", "Smartphone", "Tablet"]
    
    for i, idx in enumerate(selected_indices):
        movie = df_movies.iloc[idx]
        movie_id = movie["MovieID"]
        genres = movie["Genre"].lower()
        
        # Determine rating given by user based on their genre affinity
        if "dramas" in genres or "action" in genres or "sci-fi" in genres:
            rating = random.choices([5, 4, 3, 2], weights=[0.45, 0.40, 0.10, 0.05])[0]
        elif "horror" in genres:
            rating = random.choices([1, 2, 3], weights=[0.60, 0.30, 0.10])[0]
        else:
            rating = random.choices([3, 4, 2, 5, 1], weights=[0.40, 0.30, 0.15, 0.10, 0.05])[0]
            
        # Watch duration percent matches rating (high rating = finished the movie)
        if rating == 5:
            duration = random.randint(95, 100)
        elif rating == 4:
            duration = random.randint(80, 100)
        elif rating == 3:
            duration = random.randint(40, 80)
        else:
            duration = random.randint(5, 30)
            
        history.append({
            "WatchID": f"W{100000 + i}",
            "MovieID": movie_id,
            "WatchTimestamp": dates[i],
            "UserRating": rating,
            "WatchDurationPercent": duration,
            "WatchDevice": random.choices(devices, weights=[0.55, 0.25, 0.12, 0.08])[0]
        })
        
    return pd.DataFrame(history)

def preprocess_data():
    try:
        df_movies = load_and_clean_catalog()
    except FileNotFoundError as e:
        print(e)
        return
        
    df_history = generate_viewing_history(df_movies, 1000)
    
    # Save cleaned metadata
    df_movies.to_csv("movies_metadata.csv", index=False)
    print("Saved 'movies_metadata.csv'")
    
    # Extract features from WatchTimestamp
    df_history["WatchYear"] = df_history["WatchTimestamp"].dt.year
    df_history["WatchMonth"] = df_history["WatchTimestamp"].dt.month
    df_history["WatchDayName"] = df_history["WatchTimestamp"].dt.day_name()
    df_history["WatchHour"] = df_history["WatchTimestamp"].dt.hour
    df_history["IsWeekend"] = df_history["WatchTimestamp"].dt.dayofweek.isin([4, 5, 6]).astype(int)
    
    def get_time_of_day(hour):
        if 5 <= hour < 12: return "Morning"
        elif 12 <= hour < 17: return "Afternoon"
        elif 17 <= hour < 21: return "Evening"
        elif 21 <= hour < 24: return "Night"
        else: return "Late Night"
        
    df_history["TimeOfDay"] = df_history["WatchHour"].apply(get_time_of_day)
    
    # Clean timestamp back to a standard string representation
    df_history["WatchTimestamp"] = df_history["WatchTimestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    
    # Calculate binge sessions (watches within 3 hours of the previous watch)
    print("Flagging binge watching sessions...")
    df_history["WatchTimestamp_dt"] = pd.to_datetime(df_history["WatchTimestamp"])
    time_diff = df_history["WatchTimestamp_dt"].diff()
    
    new_session_flag = (time_diff > pd.Timedelta(hours=3)) | (time_diff.isna())
    df_history["SessionID"] = new_session_flag.cumsum()
    
    session_counts = df_history.groupby("SessionID")["WatchID"].transform("count")
    df_history["IsBingeSession"] = (session_counts >= 3).astype(int)
    
    # Drop temporary datetime column
    df_history = df_history.drop(columns=["WatchTimestamp_dt"])
    
    # Save cleaned history dataset
    df_history.to_csv("cleaned_viewing_history.csv", index=False)
    print("Saved 'cleaned_viewing_history.csv'")

if __name__ == "__main__":
    preprocess_data()
