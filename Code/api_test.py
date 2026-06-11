import requests

API_TOKEN = "Qu_x0G.y54xEer8VqAErDitCyLwtwaOphNNqL31sGiiZrVg"

headers = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type": "application/json"
}

url = "https://edstem.org/api/courses/33830/threads"

res = requests.get(url, headers=headers)

data = res.json()

for t in data.get("threads", []):
    print(t["id"], t["title"])