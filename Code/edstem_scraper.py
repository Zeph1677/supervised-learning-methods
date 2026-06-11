import requests
import time
import json
from typing import List, Dict

class EdStemScraper:
    def __init__(self, api_token: str, course_id: int):
        self.api_token = api_token
        self.course_id = course_id
        self.base_url = "https://edstem.org/api"
        
        self.headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json"
        }

    # ========================
    # 基础请求（带错误处理）
    # ========================
    def _get(self, url: str):
        res = requests.get(url, headers=self.headers)
        
        if res.status_code != 200:
            raise Exception(f"Request failed: {res.status_code}, {res.text}")
        
        return res.json()

    # ========================
    # 获取所有 threads（含分页）
    # ========================
    def get_all_threads(self) -> List[Dict]:
        threads = []
        page = 1

        while True:
            url = f"{self.base_url}/courses/{self.course_id}/threads?page={page}"
            data = self._get(url)

            batch = data.get("threads", [])
            if not batch:
                break

            threads.extend(batch)

            print(f"[INFO] Page {page}: fetched {len(batch)} threads")

            page += 1
            time.sleep(0.3)  # 防止限流

        print(f"[INFO] Total threads: {len(threads)}")
        return threads

    # ========================
    # 获取单个 thread 详情
    # ========================
    def get_thread_detail(self, thread_id: int) -> Dict:
        url = f"{self.base_url}/threads/{thread_id}"
        return self._get(url)

    # ========================
    # 批量获取所有 thread 内容
    # ========================
    def get_all_thread_details(self, threads: List[Dict]) -> List[Dict]:
        results = []

        for i, t in enumerate(threads):
            thread_id = t["id"]

            try:
                detail = self.get_thread_detail(thread_id)
                thread_data = detail.get("thread", {})

                results.append({
                    "id": thread_id,
                    "title": thread_data.get("title", ""),
                    "content": thread_data.get("content", ""),
                    "created_at": thread_data.get("created_at", ""),
                })

                print(f"[INFO] ({i+1}/{len(threads)}) fetched thread {thread_id}")

            except Exception as e:
                print(f"[ERROR] thread {thread_id}: {e}")

            time.sleep(0.3)

        return results

    # ========================
    # 过滤考试相关内容
    # ========================
    def filter_exam_threads(self, threads: List[Dict]) -> List[Dict]:
        keywords = ["exam", "final", "midterm", "assessment", "test"]

        results = []

        for t in threads:
            text = (t["title"] + " " + t["content"]).lower()

            if any(k in text for k in keywords):
                results.append(t)

        print(f"[INFO] Exam-related threads: {len(results)}")
        return results

    # ========================
    # 保存数据
    # ========================
    def save_json(self, data: List[Dict], filename: str):
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"[INFO] Saved to {filename}")


# ========================
# 主程序
# ========================
if __name__ == "__main__":
    API_TOKEN = "28gAFA.uqc6dYNsL8rym1ANuRptBBVwyeYaPDujzwBFDJbi"
    COURSE_ID = 33830

    scraper = EdStemScraper(API_TOKEN, COURSE_ID)

    # 1️⃣ 获取所有帖子
    threads = scraper.get_all_threads()

    # 2️⃣ 获取详细内容
    details = scraper.get_all_thread_details(threads)

    # 3️⃣ 过滤考试信息
    exam_threads = scraper.filter_exam_threads(details)

    # 4️⃣ 保存
    scraper.save_json(details, "all_threads.json")
    scraper.save_json(exam_threads, "exam_threads.json")