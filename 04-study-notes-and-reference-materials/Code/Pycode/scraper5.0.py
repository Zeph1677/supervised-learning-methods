import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


class TokenSession:
    def __init__(self, api_token: str, request_delay: float = 0.15):
        self.api_token = api_token.strip()
        self.request_delay = request_delay
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        })
        self.last_request = 0.0

    def get(self, url, params=None, timeout=15):
        if time.time() - self.last_request < self.request_delay:
            time.sleep(self.request_delay)
        self.last_request = time.time()

        for attempt in range(5):
            try:
                response = self.session.get(url, params=params, timeout=timeout)
            except requests.RequestException:
                time.sleep(1 + attempt)
                continue

            if response.status_code == 429:
                wait = 2.0 + attempt
                time.sleep(wait)
                continue

            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError:
                    return None

            if response.status_code in (500, 502, 503, 504):
                time.sleep(1 + attempt)
                continue

            return None

        return None


class EdStemMultiScraper:
    def __init__(self, course_id: int, token_list: list[str], max_workers: int = 10):
        self.course_id = course_id
        self.sessions = [TokenSession(token) for token in token_list if token.strip()]
        if not self.sessions:
            raise ValueError("No valid API tokens found.")

        self.base_course_url = f"https://edstem.org/api/courses/{course_id}"
        self.base_threads_url = f"{self.base_course_url}/threads"
        self.token_index = 0
        self.max_workers = max_workers

    def next_session(self) -> TokenSession:
        session = self.sessions[self.token_index]
        self.token_index = (self.token_index + 1) % len(self.sessions)
        return session

    def safe_get(self, url, params=None):
        session = self.next_session()
        return session.get(url, params=params)

    def fetch_course_endpoints(self) -> dict:
        endpoints = {
            "course": self.base_course_url,
            "threads": self.base_threads_url,
            "announcements": f"{self.base_course_url}/announcements",
            "assignments": f"{self.base_course_url}/assignments",
            "activities": f"{self.base_course_url}/activities",
            "materials": f"{self.base_course_url}/materials",
            "sections": f"{self.base_course_url}/sections",
            "modules": f"{self.base_course_url}/modules",
            "users": f"{self.base_course_url}/users",
        }

        results = {}
        for name, url in endpoints.items():
            print(f"Fetching {name} metadata...")
            data = self.safe_get(url)
            results[name] = data
            if data is None:
                print(f"  skipped {name} (no response or non-200)")
            else:
                print(f"  got {name}")

        return results

    def fetch_all_threads(self, per_page: int = 50) -> list[dict]:
        page = 1
        all_threads = []

        while True:
            print(f"Fetching thread page {page}...")
            data = self.safe_get(self.base_threads_url, params={"page": page, "per_page": per_page, "sort": "newest"})

            if not data:
                print(f"  page {page} returned no data, retrying once")
                data = self.safe_get(self.base_threads_url, params={"page": page, "per_page": per_page, "sort": "newest"})
                if not data:
                    break

            threads = data.get("threads", [])
            if not threads:
                print(f"  no threads on page {page}, stopping")
                break

            all_threads.extend(threads)
            print(f"  page {page} -> {len(threads)} threads")
            page += 1

        print(f"Total thread summaries: {len(all_threads)}")
        return all_threads

    def fetch_thread_detail(self, thread_id: int) -> dict | None:
        url = f"https://edstem.org/api/threads/{thread_id}"
        data = self.safe_get(url)
        if not data:
            return None

        thread = data.get("thread") or {}
        return thread

    def fetch_thread_details(self, thread_ids: list[int]) -> list[dict]:
        print(f"Fetching {len(thread_ids)} thread details with {self.max_workers} workers...")
        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.fetch_thread_detail, tid): tid for tid in thread_ids}
            for idx, future in enumerate(as_completed(futures), 1):
                detail = future.result()
                if detail:
                    results.append(detail)
                if idx % 20 == 0 or idx == len(futures):
                    print(f"  details progress: {idx}/{len(futures)}")
        return results

    @staticmethod
    def save_json(name: str, data, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def load_tokens_from_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    course_id = int(os.getenv("EDSTEM_COURSE_ID", "33830"))
    token_file = Path(__file__).resolve().parent / "api_list.txt"
    tokens = load_tokens_from_file(token_file)

    if not tokens:
        env_keys = os.getenv("EDSTEM_API_KEYS", "")
        tokens = [k.strip() for k in env_keys.split(",") if k.strip()]

    if not tokens:
        raise ValueError("No API tokens found. Put them in Code/api_list.txt or set EDSTEM_API_KEYS.")

    out_dir = Path(__file__).resolve().parent / "output"
    scraper = EdStemMultiScraper(course_id=course_id, token_list=tokens, max_workers=min(20, len(tokens) * 4))

    metadata = scraper.fetch_course_endpoints()
    scraper.save_json("course_metadata", metadata, out_dir)

    all_threads = scraper.fetch_all_threads()
    scraper.save_json("threads", all_threads, out_dir)

    thread_ids = [thread["id"] for thread in all_threads if thread.get("id")]
    details = scraper.fetch_thread_details(thread_ids)
    scraper.save_json("thread_details", details, out_dir)

    print("All done. Output written to:")
    for path in sorted(out_dir.glob("*.json")):
        print("  ", path)


if __name__ == "__main__":
    main()
