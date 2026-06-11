import requests
import time
import json
import re

class EdStemScraper:
    def __init__(self, course_id, api_token):
        self.course_id = course_id
        self.api_token = api_token.strip()  # 防止隐藏字符

        self.base_url = f"https://edstem.org/api/courses/{course_id}/threads"

        self.headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json"
        }

    def _get(self, url, params=None):
        res = requests.get(url, headers=self.headers, params=params)
        if res.status_code != 200:
            print(f"[ERROR] {res.status_code} - {res.text}")
            return None
        return res.json()

    def get_all_threads(self):
        page = 1
        all_threads = []

        start_all = time.time()

        while True:
            t1 = time.time()

            params = {
                "page": page,
                "per_page": 20
            }

            data = self._get(self.base_url, params=params)
            if not data or "threads" not in data:
                print("[STOP] No more data")
                break

            threads = data["threads"]
            if not threads:
                print("[STOP] Empty page")
                break

            all_threads.extend(threads)

            t2 = time.time()
            per_page_time = t2 - t1

            # ETA估算（假设最多500页，可动态收敛）
            estimated_total_pages = 500  
            remaining_pages = estimated_total_pages - page
            eta = remaining_pages * per_page_time

            print(f"[INFO] Page {page}: fetched {len(threads)} threads | {per_page_time:.2f}s | ETA ~ {eta/60:.1f} min")

            page += 1
            time.sleep(0.3)  # 防止限速

        total_time = time.time() - start_all
        print(f"[DONE] Total threads: {len(all_threads)} | Time: {total_time:.1f}s")

        return all_threads

    def get_thread_detail(self, thread_id):
        url = f"https://edstem.org/api/threads/{thread_id}"
        return self._get(url)

    def extract_exam_related(self, threads):
        keywords = [
            "exam", "final", "midterm",
            "cheat sheet", "formula sheet",
            "test", "assessment"
        ]

        results = []

        for t in threads:
            title = t.get("title", "").lower()

            if any(k in title for k in keywords):
                results.append({
                    "id": t["id"],
                    "title": t["title"]
                })

        return results

    def fetch_exam_details(self, exam_threads):
        detailed = []

        for t in exam_threads:
            detail = self.get_thread_detail(t["id"])
            if not detail:
                continue

            content = detail.get("thread", {}).get("content", "")

            # 简单清洗HTML
            clean_text = re.sub("<.*?>", "", content)

            detailed.append({
                "title": t["title"],
                "content": clean_text
            })

            print(f"[DETAIL] {t['title']}")
            time.sleep(0.2)

        return detailed

    def save_to_json(self, data, filename):
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    COURSE_ID = 33830
    API_TOKEN = "28gAFA.uqc6dYNsL8rym1ANuRptBBVwyeYaPDujzwBFDJbi"

    scraper = EdStemScraper(COURSE_ID, API_TOKEN)

    # 1️⃣ 抓所有threads
    threads = scraper.get_all_threads()

    # 2️⃣ 提取考试相关
    exam_threads = scraper.extract_exam_related(threads)
    print(f"[INFO] Found {len(exam_threads)} exam-related threads")

    # 3️⃣ 抓详细内容
    exam_details = scraper.fetch_exam_details(exam_threads)

    # 4️⃣ 保存
    scraper.save_to_json(exam_details, "exam_threads.json")

    print("[SUCCESS] Saved to exam_threads.json")