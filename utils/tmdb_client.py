
import os
from dotenv import load_dotenv
from curl_cffi import requests

load_dotenv()

TMDB_TOKEN = os.getenv("TMDB_BEARER_TOKEN")

BASE_URL = "https://api.themoviedb.org/3"

HEADERS = {
    "Authorization": f"Bearer {TMDB_TOKEN}",
    "accept": "application/json"
}


def search_movie(movie_title):
    """Search for a movie using its title."""

    if not TMDB_TOKEN:
        raise ValueError("TMDB Bearer Token missing in .env")

    url = f"{BASE_URL}/search/movie"

    params = {
        "query": movie_title,
        "language": "en-US",
        "include_adult": False
    }

    response = requests.get(
        url,
        headers=HEADERS,
        params=params,
        impersonate="chrome",
        timeout=30
    )

    response.raise_for_status()

    return response.json().get("results", [])


def get_movie_details(movie_id):
    """Fetch detailed metadata for a movie."""

    url = f"{BASE_URL}/movie/{movie_id}"

    response = requests.get(
        url,
        headers=HEADERS,
        params={"language": "en-US"},
        impersonate="chrome",
        timeout=30
    )

    response.raise_for_status()

    return response.json()
