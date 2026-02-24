import urllib.request
import urllib.parse
import json


# Open-Meteo geocoding API to resolve city name -> lat/lon
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
# Open-Meteo weather API (free, no key needed)
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes
WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


def get_weather(city: str) -> str:
    """Fetch current weather for a city using the Open-Meteo free API. Prefers US results."""
    # Step 1: Geocode city name to coordinates (fetch multiple, prefer US)
    params = urllib.parse.urlencode({"name": city, "count": 10, "format": "json"})
    try:
        with urllib.request.urlopen(f"{GEOCODE_URL}?{params}", timeout=10) as resp:
            geo = json.loads(resp.read())
    except Exception as e:
        return f"Error looking up city: {e}"

    if "results" not in geo or not geo["results"]:
        return f"Could not find city: {city}"

    # Prefer US results, fall back to first result
    results = geo["results"]
    loc = next(
        (r for r in results if r.get("country_code") == "US"),
        results[0]
    )
    lat, lon = loc["latitude"], loc["longitude"]
    resolved_name = loc.get("name", city)
    country = loc.get("country", "")

    # Step 2: Fetch current weather
    weather_params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
    })
    try:
        with urllib.request.urlopen(f"{WEATHER_URL}?{weather_params}", timeout=10) as resp:
            weather = json.loads(resp.read())
    except Exception as e:
        return f"Error fetching weather: {e}"

    cur = weather.get("current", {})
    temp = cur.get("temperature_2m", "?")
    feels_like = cur.get("apparent_temperature", "?")
    humidity = cur.get("relative_humidity_2m", "?")
    wind = cur.get("wind_speed_10m", "?")
    code = cur.get("weather_code", -1)
    condition = WMO_CODES.get(code, "Unknown")

    return (
        f"Weather for {resolved_name}, {country}: "
        f"{condition}, {temp}F (feels like {feels_like}F), "
        f"humidity {humidity}%, wind {wind} mph"
    )
