import requests
import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

TOKEN = "Qu_x0G.y54xEer8VqAErDitCyLwtwaOphNNqL31sGiiZrVg"

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

# 你刚刚看到的某个 thread id
THREAD_ID = 3410724

url = f"https://edstem.org/api/threads/{THREAD_ID}"

r = requests.get(url, headers=headers, timeout=15)

print("STATUS:", r.status_code)

try:
    data = r.json()
except Exception as e:
    print("JSON ERROR:", e)
    print(r.text)
    exit()

# =========================
# 完整结构输出
# =========================
print("\n===== FULL THREAD JSON =====\n")
print(json.dumps(data, indent=2, ensure_ascii=False))

# =========================
# 提取关键字段（结构理解用）
# =========================
thread = data.get("thread", {})

print("\n===== KEY FIELDS =====")
print("id:", thread.get("id"))
print("title:", thread.get("title"))
print("category:", thread.get("category"))
print("created_at:", thread.get("created_at"))

print("\n===== CONTENT (RAW) =====")
print(thread.get("content", "")[:1000])  # 只截前1000字符