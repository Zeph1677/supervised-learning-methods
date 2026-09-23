import requests
import time
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock


class SafeEdStemScraper:
    def __init__(self, course_id, api_token):
        self.course_id = course_id
        self.base_url = f"https://edstem.org/api/courses/{course_id}/threads"

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_token.strip()}",
            "Content-Type": "application/json"
        })

        self.lock = Lock()
        self.request_delay = 0.15   # ⭐ 保守限速（关键）

    # =========================
    # 带限速 GET
    # =========================
    def get(self, url, params=None):
        time.sleep(self.request_delay)

        try:
            r = self.session.get(url, params=params, timeout=15)

            if r.status_code == 429:
                time.sleep(2.5)
                return self.get(url, params)

            if r.status_code != 200:
                return None

            return r.json()

        except Exception:
            return None

    # =========================
    # 1. 全量分页（关键修复）
    # =========================
    def fetch_all_threads(self):
        page = 1
        all_threads = []

        while True:
            params = {
                "page": page,
                "per_page": 50,
                "sort": "newest"
            }

            data = self.get(self.base_url, params)

            if not data:
                break

            threads = data.get("threads", [])

            if len(threads) == 0:
                # ❗不能直接 break（可能中间空页）
                # 再试 1 次确认
                retry = self.get(self.base_url, params)
                if not retry or len(retry.get("threads", [])) == 0:
                    break
                threads = retry["threads"]

            all_threads.extend(threads)

            print(f"[PAGE {page}] {len(threads)} threads")

            page += 1

        print(f"[DONE] total threads: {len(all_threads)}")
        return all_threads

    # =========================
    # 2. exam过滤（本地做）
    # =========================
    def filter_exam(self, threads):
        keys = ["exam", "final", "midterm", "assessment", "quiz", "cheat"]

        return [
            t for t in threads
            if any(k in (t.get("title") or "").lower() for k in keys)
        ]

    # =========================
    # 3. detail抓取（完整内容）
    # =========================
    def fetch_detail(self, thread_id):
        url = f"https://edstem.org/api/threads/{thread_id}"
        data = self.get(url)

        if not data:
            return None

        t = data.get("thread", {})

        content = t.get("content", "")

        # 清理 HTML
        clean = re.sub("<.*?>", "", content)

        return {
            "id": thread_id,
            "title": t.get("title"),
            "content": clean
        }

    # =========================
    # 4. 并发抓 detail（安全版）
    # =========================
    def fetch_details(self, threads, max_workers=10):
        results = []

        print(f"[DETAIL] workers={max_workers}")

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(self.fetch_detail, t["id"]): t["id"]
                for t in threads
            }

            for i, f in enumerate(as_completed(futures), 1):
                r = f.result()

                if r:
                    results.append(r)

                if i % 10 == 0:
                    print(f"[PROGRESS] {i}/{len(futures)}")

        return results

    # =========================
    # 5. 保存
    # =========================
    def save(self, data, filename):
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    COURSE_ID = 33830
    API_TOKEN = "28gAFA.uqc6dYNsL8rym1ANuRptBBVwyeYaPDujzwBFDJbi"

    scraper = SafeEdStemScraper(COURSE_ID, API_TOKEN)

    # 1. 全量 threads
    threads = scraper.fetch_all_threads()

    # 2. exam filter
    exam_threads = scraper.filter_exam(threads)

    # 3. detail 并发（安全）
    details = scraper.fetch_details(
        exam_threads,
        max_workers=8   # ⭐ 保守推荐：5~10
    )

    # 4. 保存
    scraper.save(details, "exam_threads.json")

    print("[DONE] saved exam_threads.json")