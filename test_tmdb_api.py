
import os
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("TMDB_BEARER_TOKEN")

if not TOKEN:
    raise ValueError("TMDB token not found. Check your .env file.")

url = "https://api.themoviedb.org/3/search/movie"

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "accept": "application/json"
}

params = {
    "query": "Dhurandhar",
    "language": "en-US"
}

try:
    response = requests.get(
        url,
        headers=headers,
        params=params,
        timeout=20
    )

    response.raise_for_status()
    data = response.json()

    print("\nTMDB CONNECTION SUCCESSFUL!")
    print("Movies found:", data.get("total_results", 0))

    for movie in data.get("results", [])[:5]:
        print("\nTitle:", movie.get("title"))
        print("Release:", movie.get("release_date"))
        print("Overview:", movie.get("overview", "No overview")[:150])

except requests.exceptions.HTTPError:
    print("HTTP Error:", response.status_code)
    print("Check your TMDB credentials.")

except requests.exceptions.RequestException as error:
    print("Connection Error:", error)
