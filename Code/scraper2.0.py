import requests
import time
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed


class EdStemScraperFast:
    def __init__(self, course_id, api_token):
        self.course_id = course_id
        self.api_token = api_token.strip()

        self.base_url = f"https://edstem.org/api/courses/{course_id}/threads"

        self.headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json"
        }

        # 🔥 使用 session（更快）
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    # =========================
    # 基础 GET
    # =========================
    def _get(self, url, params=None):
        try:
            res = self.session.get(url, params=params, timeout=10)

            if res.status_code == 429:
                print("[WARN] Rate limited, sleeping 2s...")
                time.sleep(2)
                return self._get(url, params)

            if res.status_code != 200:
                print(f"[ERROR] {res.status_code}")
                return None

            return res.json()

        except Exception as e:
            print("[ERROR]", e)
            return None

    # =========================
    # 拉 threads（分页）
    # =========================
    def get_all_threads(self, max_pages=20):
        page = 1
        all_threads = []

        while page <= max_pages:
            params = {"page": page, "per_page": 50}

            data = self._get(self.base_url, params=params)

            if not data or "threads" not in data:
                break

            threads = data["threads"]
            if not threads:
                break

            all_threads.extend(threads)

            print(f"[INFO] page {page} -> {len(threads)} threads")

            page += 1

        print(f"[DONE] total threads: {len(all_threads)}")
        return all_threads

    # =========================
    # 关键词过滤（提前减少请求）
    # =========================
    def filter_exam_threads(self, threads):
        keywords = [
            "exam", "final", "midterm",
            "assessment", "quiz",
            "cheat sheet", "formula"
        ]

        filtered = []

        for t in threads:
            title = (t.get("title") or "").lower()

            if any(k in title for k in keywords):
                filtered.append(t)

        print(f"[INFO] filtered exam threads: {len(filtered)}")
        return filtered

    # =========================
    # 单线程 detail 请求
    # =========================
    def _fetch_detail(self, thread):
        thread_id = thread["id"]

        url = f"https://edstem.org/api/threads/{thread_id}"
        data = self._get(url)

        if not data:
            return None

        content = data.get("thread", {}).get("content", "")

        # 清理HTML
        clean = re.sub("<.*?>", "", content)

        return {
            "id": thread_id,
            "title": thread["title"],
            "content": clean
        }

    # =========================
    # 🔥 并发抓 detail（核心加速）
    # =========================
    def fetch_details_parallel(self, threads, max_workers=20):
        results = []

        print(f"[INFO] starting parallel fetch with workers={max_workers}")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(self._fetch_detail, t) for t in threads]

            for i, f in enumerate(as_completed(futures), 1):
                r = f.result()
                if r:
                    results.append(r)

                if i % 10 == 0:
                    print(f"[INFO] processed {i}/{len(futures)}")

        print(f"[DONE] fetched details: {len(results)}")
        return results

    # =========================
    # 保存
    # =========================
    def save(self, data, filename):
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# =========================
# 主程序
# =========================
if __name__ == "__main__":

    COURSE_ID = 33830
    API_TOKEN = "28gAFA.uqc6dYNsL8rym1ANuRptBBVwyeYaPDujzwBFDJbi"

    scraper = EdStemScraperFast(COURSE_ID, API_TOKEN)

    # 1️⃣ 拉 threads
    threads = scraper.get_all_threads(max_pages=20)

    # 2️⃣ 过滤 exam
    exam_threads = scraper.filter_exam_threads(threads)

    # 3️⃣ 并发抓 detail（🔥提速核心）
    # ⚠️ 推荐 10~30，太高容易429
    details = scraper.fetch_details_parallel(
        exam_threads,
        max_workers=25
    )

    # 4️⃣ 保存
    scraper.save(details, "exam_threads.json")

    print("[SUCCESS] saved exam_threads.json")