
from utils.tmdb_client import search_movie, get_movie_details

movies = search_movie("Dhurandhar")

if movies:
    movie = movies[0]

    print("Movie:", movie["title"])
    print("TMDB ID:", movie["id"])
    print("Release Date:", movie.get("release_date"))
    print("Overview:", movie.get("overview"))

    details = get_movie_details(movie["id"])

    print("\nGENRES:")
    for genre in details.get("genres", []):
        print("-", genre["name"])

    print("\nRUNTIME:", details.get("runtime"), "minutes")
    print("RATING:", details.get("vote_average"))
else:
    print("No movies found.")
