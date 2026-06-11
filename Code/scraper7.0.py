import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


class TokenSession:
    def __init__(self, token: str, request_delay: float = 0.15, max_retries: int = 5):
        self.token = token.strip()
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.last_request = 0.0
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

    def get(self, url: str, params: dict | None = None, timeout: int = 15) -> dict | None:
        now = time.time()
        if now - self.last_request < self.request_delay:
            time.sleep(self.request_delay)
        self.last_request = time.time()

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=timeout)
            except requests.RequestException as exc:
                print(f"[WARN] request failed ({exc}), retry {attempt}/{self.max_retries}")
                time.sleep(1 + attempt)
                continue

            if response.status_code == 429:
                wait = min(2 ** (attempt - 1), 30)
                print(f"[WARN] 429 Too Many Requests; waiting {wait}s (attempt {attempt})")
                time.sleep(wait)
                continue

            if response.status_code in {500, 502, 503, 504}:
                print(f"[WARN] server error {response.status_code}; retry {attempt}/{self.max_retries}")
                time.sleep(1 + attempt)
                continue

            if response.status_code != 200:
                print(f"[WARN] HTTP {response.status_code} for {url} ({params})")
                return None

            try:
                return response.json()
            except ValueError:
                print(f"[WARN] invalid JSON response for {url}")
                return None

        print(f"[ERROR] failed to fetch {url} after {self.max_retries} retries")
        return None


class EdStemScraper:
    def __init__(self, course_id: int, tokens: list[str], output_dir: Path, max_workers: int = 10):
        if not tokens:
            raise ValueError("No API tokens available.")
        self.course_id = course_id
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sessions = [TokenSession(token) for token in tokens if token.strip()]
        if not self.sessions:
            raise ValueError("No valid API tokens available.")
        self.token_index = 0
        self.max_workers = max_workers
        self.course_url = f"https://edstem.org/api/courses/{course_id}"
        self.threads_url = f"{self.course_url}/threads"

    def next_session(self) -> TokenSession:
        session = self.sessions[self.token_index]
        self.token_index = (self.token_index + 1) % len(self.sessions)
        return session

    def safe_get(self, url: str, params: dict | None = None) -> dict | None:
        session = self.next_session()
        return session.get(url, params=params)

    def fetch_course_metadata(self) -> dict:
        endpoints = {
            "course": self.course_url,
            "threads": self.threads_url,
            "announcements": f"{self.course_url}/announcements",
            "assignments": f"{self.course_url}/assignments",
            "activities": f"{self.course_url}/activities",
            "materials": f"{self.course_url}/materials",
            "users": f"{self.course_url}/users",
        }
        metadata = {}
        for name, url in endpoints.items():
            print(f"Fetching {name} metadata...")
            metadata[name] = self.safe_get(url)
            if metadata[name] is None:
                print(f"  skipped {name}: no response")
            else:
                print(f"  got {name}")
        return metadata

    def fetch_all_threads(self, per_page: int = 50) -> list[dict]:
        all_threads: list[dict] = []
        page = 1
        while True:
            print(f"Fetching thread summary page {page}...")
            data = self.safe_get(self.threads_url, params={"page": page, "per_page": per_page, "sort": "newest"})
            if data is None:
                print(f"  no data on page {page}, stopping")
                break

            threads = data.get("threads", [])
            if not threads:
                print(f"  page {page} returned empty threads, finished")
                break

            all_threads.extend(threads)
            print(f"  page {page}: {len(threads)} threads, total {len(all_threads)}")
            page += 1

        print(f"Total thread summaries fetched: {len(all_threads)}")
        return all_threads

    def fetch_thread_detail(self, thread_id: int) -> dict | None:
        url = f"https://edstem.org/api/threads/{thread_id}"
        return self.safe_get(url)

    def fetch_thread_details(self, thread_ids: list[int]) -> list[dict]:
        print(f"Fetching {len(thread_ids)} thread details with {self.max_workers} workers...")
        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.fetch_thread_detail, thread_id): thread_id for thread_id in thread_ids}
            for idx, future in enumerate(as_completed(futures), 1):
                result = future.result()
                if result:
                    results.append(result)
                if idx % 20 == 0 or idx == len(futures):
                    print(f"  detail progress {idx}/{len(futures)}")
        return results

    def save_json(self, filename: str, data) -> Path:
        path = self.output_dir / f"{filename}.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {path}")
        return path

    def run(self, per_page: int = 50):
        metadata = self.fetch_course_metadata()
        self.save_json("course_metadata", metadata)

        threads = self.fetch_all_threads(per_page=per_page)
        self.save_json("threads", threads)

        thread_ids = [thread.get("id") for thread in threads if thread.get("id")]
        details = self.fetch_thread_details(thread_ids)
        self.save_json("thread_details", details)

        print("\nAll done. Files written to:")
        for path in sorted(self.output_dir.glob("*.json")):
            print("  ", path)


def load_tokens(token_file: Path) -> list[str]:
    tokens: list[str] = []
    if token_file.exists():
        tokens = [line.strip() for line in token_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not tokens:
        env_token = os.getenv("EDSTEM_API_TOKEN")
        if env_token:
            tokens = [env_token.strip()]
    if not tokens:
        env_keys = os.getenv("EDSTEM_API_KEYS", "")
        tokens = [key.strip() for key in env_keys.split(",") if key.strip()]
    return tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EdStem course scraper 7.0")
    parser.add_argument("--course-id", type=int, default=int(os.getenv("EDSTEM_COURSE_ID", "33830")), help="EdStem course ID")
    parser.add_argument("--token-file", type=Path, default=Path(__file__).resolve().parent / "api_list.txt", help="Path to token file")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output", help="Output directory")
    parser.add_argument("--max-workers", type=int, default=10, help="Maximum concurrent detail requests")
    parser.add_argument("--per-page", type=int, default=50, help="Threads per page")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokens = load_tokens(args.token_file)
    if not tokens:
        raise SystemExit("No API tokens found. Put them in api_list.txt or set EDSTEM_API_TOKEN / EDSTEM_API_KEYS.")

    scraper = EdStemScraper(course_id=args.course_id, tokens=tokens, output_dir=args.output_dir, max_workers=args.max_workers)
    scraper.run(per_page=args.per_page)


if __name__ == "__main__":
    main()
