
import os
from dotenv import load_dotenv
from curl_cffi import requests

load_dotenv()

token = os.getenv("TMDB_BEARER_TOKEN")

if not token:
    raise ValueError("TMDB token not found in .env")

url = "https://api.themoviedb.org/3/search/movie"

headers = {
    "Authorization": f"Bearer {token}",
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
        impersonate="chrome",
        timeout=30
    )

    print("HTTP Status:", response.status_code)

    response.raise_for_status()

    data = response.json()

    print("\nTMDB CONNECTION SUCCESSFUL!")
    print("Total results:", data.get("total_results", 0))

    for movie in data.get("results", [])[:5]:
        print("\nTitle:", movie.get("title"))
        print("Release:", movie.get("release_date"))
        print("Overview:", movie.get("overview", "")[:150])

except Exception as error:
    print("TMDB test failed:", type(error).__name__, error)
