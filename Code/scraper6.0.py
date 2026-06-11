import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


class EdStemScraper:

    def __init__(self, course_id, token, output_dir=None, request_delay=0.15, max_workers=6, retries=3):
        self.base_url = f"https://edstem.org/api/courses/{course_id}/threads"
        self.thread_url = "https://edstem.org/api/threads/{thread_id}"
        self.output_dir = Path(output_dir or Path(__file__).resolve().parent)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token.strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

        self.delay = request_delay
        self.max_workers = max_workers
        self.retries = retries
        self.html_tag_pattern = re.compile(r"<.*?>")

    # =========================
    # 安全 GET（防 429 / 重试）
    # =========================
    def get(self, url, params=None):
        for attempt in range(1, self.retries + 1):
            time.sleep(self.delay)
            try:
                response = self.session.get(url, params=params, timeout=15)
            except requests.RequestException as exc:
                print(f"[WARN] request exception: {exc} (attempt {attempt}/{self.retries})")
                if attempt < self.retries:
                    time.sleep(1)
                continue

            if response.status_code == 429:
                wait = min(2 ** (attempt - 1), 30)
                print(f"[WARN] 429 Too Many Requests, retrying in {wait}s ({attempt}/{self.retries})")
                time.sleep(wait)
                continue

            if response.status_code != 200:
                print(f"[WARN] HTTP {response.status_code} for {url} page={params.get('page') if params else '-'}")
                if attempt < self.retries:
                    time.sleep(1)
                continue

            try:
                return response.json()
            except ValueError:
                print(f"[WARN] failed to decode JSON from {url}")
                if attempt < self.retries:
                    time.sleep(1)
                continue

        return None

    # =========================
    # 全量 threads
    # =========================
    def fetch_all_threads(self, per_page=50):
        page = 1
        all_threads = []

        while True:
            data = self.get(self.base_url, {"page": page, "per_page": per_page, "sort": "newest"})
            if not data:
                print(f"[INFO] no data returned for page {page}; stopping")
                break

            threads = data.get("threads", [])
            if not threads:
                print(f"[INFO] no threads found on page {page}; finished")
                break

            all_threads.extend(threads)
            print(f"[PAGE {page}] threads={len(threads)} total={len(all_threads)}")
            page += 1

        print(f"[TOTAL THREADS] {len(all_threads)}")
        return all_threads

    # =========================
    # 分类（按 category）
    # =========================
    def split_by_category(self, threads, exam_categories=None):
        exam_categories = exam_categories or ["Final Exam"]
        exam_data = [t for t in threads if t.get("category") in exam_categories]
        return threads, exam_data

    # =========================
    # 获取单个 thread detail
    # =========================
    def fetch_detail(self, thread_id):
        url = self.thread_url.format(thread_id=thread_id)
        data = self.get(url)
        if not data:
            return None

        thread = data.get("thread", {})
        content = thread.get("content", "")
        clean_content = self.html_tag_pattern.sub("", content)

        return {
            "id": thread_id,
            "title": thread.get("title"),
            "category": thread.get("category"),
            "content": clean_content,
        }

    # =========================
    # 并发 detail
    # =========================
    def fetch_details(self, threads):
        if not threads:
            return []

        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.fetch_detail, t["id"]): t["id"] for t in threads}
            for index, future in enumerate(as_completed(futures), start=1):
                detail = future.result()
                if detail:
                    results.append(detail)
                if index % 10 == 0 or index == len(futures):
                    print(f"[DETAIL] {index}/{len(futures)} fetched")

        return results

    # =========================
    # 保存 JSON
    # =========================
    def save_json(self, data, filename):
        path = self.output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[SAVE] {path}")

    # =========================
    # 运行流程
    # =========================
    def run(self):
        threads = self.fetch_all_threads()
        _, exam_threads = self.split_by_category(threads)

        print("\n[ALL DETAILS]")
        all_details = self.fetch_details(threads)

        print("\n[EXAM DETAILS]")
        exam_details = self.fetch_details(exam_threads)

        self.save_json(threads, "all_threads.json")
        self.save_json(exam_threads, "exam_threads.json")
        self.save_json(all_details, "all_details.json")
        self.save_json(exam_details, "exam_details.json")

        print(f"\n[DONE] output saved to {self.output_dir}")


if __name__ == "__main__":
    COURSE_ID = int(os.getenv("EDSTEM_COURSE_ID", "33830"))
    TOKEN = os.getenv("EDSTEM_API_TOKEN", "YOUR_API_TOKEN")

    if TOKEN == "YOUR_API_TOKEN":
        print("[WARN] 请在环境变量 EDSTEM_API_TOKEN 中设置你的 API token，或直接替换脚本中的默认值。")

    scraper = EdStemScraper(COURSE_ID, TOKEN)
    scraper.run()
