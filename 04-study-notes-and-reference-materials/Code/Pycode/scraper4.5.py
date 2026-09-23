# API_TOKEN = "_rUnDS.IxuQpBuwLFHINjrEnQgkbqw68v4yQD83SDSeFVQC"
import requests
import time
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed


class EdStemScraper:

    def __init__(self, course_id, token):

        self.base_url = f"https://edstem.org/api/courses/{course_id}/threads"

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token.strip()}",
            "Content-Type": "application/json"
        })

        self.delay = 0.15
        self.max_workers = 6
        self.retries = 3

    # =========================
    # 安全 GET（防429）
    # =========================
    def get(self, url, params=None):

        for i in range(self.retries):

            time.sleep(self.delay)

            try:
                r = self.session.get(url, params=params, timeout=15)

                try:
                    data = r.json()
                except:
                    data = None

                if r.status_code == 429:
                    time.sleep(2 ** i)
                    continue

                if r.status_code != 200:
                    time.sleep(1)
                    continue

                return data

            except:
                time.sleep(1)

        return None

    # =========================
    # 1. 全量 threads
    # =========================
    def fetch_all_threads(self):

        page = 1
        all_threads = []

        while True:

            data = self.get(self.base_url, {
                "page": page,
                "per_page": 50,
                "sort": "newest"
            })

            if not data:
                break

            threads = data.get("threads", [])

            if len(threads) == 0:
                retry = self.get(self.base_url, {
                    "page": page,
                    "per_page": 50
                })

                if retry and retry.get("threads"):
                    threads = retry["threads"]
                else:
                    continue

            all_threads.extend(threads)

            print(f"[PAGE {page}] {len(threads)}")

            page += 1

        print(f"[TOTAL THREADS] {len(all_threads)}")
        return all_threads

    # =========================
    # 2. 分类（关键：用 category 字段）
    # =========================
    def split_by_category(self, threads):

        exam_categories = ["Final Exam"]

        all_data = threads

        exam_data = [
            t for t in threads
            if t.get("category") in exam_categories
        ]

        return all_data, exam_data

    # =========================
    # 3. detail
    # =========================
    def fetch_detail(self, thread_id):

        url = f"https://edstem.org/api/threads/{thread_id}"

        data = self.get(url)

        if not data:
            return None

        t = data.get("thread", {})

        content = t.get("content", "")

        clean = re.sub("<.*?>", "", content)

        return {
            "id": thread_id,
            "title": t.get("title"),
            "category": t.get("category"),
            "content": clean
        }

    # =========================
    # 4. 并发 detail
    # =========================
    def fetch_details(self, threads):

        results = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:

            futures = {
                ex.submit(self.fetch_detail, t["id"]): t["id"]
                for t in threads
            }

            for i, f in enumerate(as_completed(futures), 1):

                r = f.result()

                if r:
                    results.append(r)

                if i % 10 == 0:
                    print(f"[DETAIL] {i}/{len(futures)}")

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
    TOKEN = "_rUnDS.IxuQpBuwLFHINjrEnQgkbqw68v4yQD83SDSeFVQC"

    scraper = EdStemScraper(COURSE_ID, TOKEN)

    # ===== 1. 全量 threads =====
    threads = scraper.fetch_all_threads()

    # ===== 2. 分类 =====
    all_threads, exam_threads = scraper.split_by_category(threads)

    # ===== 3. detail =====
    print("\n[ALL DETAILS]")
    all_details = scraper.fetch_details(all_threads)

    print("\n[EXAM DETAILS]")
    exam_details = scraper.fetch_details(exam_threads)

    # ===== 4. 保存 =====
    scraper.save(all_threads, "../all_threads.json")
    scraper.save(exam_threads, "../exam_threads.json")

    scraper.save(all_details, "../all_details.json")
    scraper.save(exam_details, "../exam_details.json")

    print("\n[DONE]")