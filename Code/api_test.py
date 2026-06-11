import requests

API_TOKEN = "28gAFA.uqc6dYNsL8rym1ANuRptBBVwyeYaPDujzwBFDJbi"

headers = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type": "application/json"
}

url = "https://edstem.org/api/courses/33830/threads"

res = requests.get(url, headers=headers)

data = res.json()

for t in data.get("threads", []):
    print(t["id"], t["title"])