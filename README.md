# Netflix Wrapped & Recommendation Engine

An end-to-end data analytics project that processes raw Netflix movie data, simulates user watch logs, models movie recommendations, and visualizes viewing patterns in an interactive Power BI dashboard.

![Dashboard Preview](dashboard_preview1.png)

![Dashboard Preview](dashboard_preview2.png)


---

## 📂 Repository Structure
* **`scripts/run_pipeline.py`**: The main orchestrator script that runs the pipeline.
* **`scripts/data_prep.py`**: Cleans raw data and simulates chronological watch logs (with binge sessions).
* **`scripts/recommender.py`**: Computes text similarities (TF-IDF & Cosine Similarity) to recommend movies.
* **`netflix_titles.csv`**: Raw Netflix movie catalog (source dataset).


---

## 🚀 How to Run the Project

1. **Install Python dependencies:**
   ```bash
   pip install pandas numpy scikit-learn
   ```

2. **Generate the dashboard datasets:**
   ```bash
   python scripts/run_pipeline.py
   ```

3. **View the Dashboard:**
   * Import the generated CSV files (`movies_metadata.csv`, `cleaned_viewing_history.csv`, `movie_recommendations.csv`, `personalized_recommendations.csv`) into **Power BI Desktop**.
   * Link the tables on `MovieID` to configure your data model.
