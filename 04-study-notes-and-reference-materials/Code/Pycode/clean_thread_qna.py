import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def load_json_file(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return data


def save_json_file(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_tokens(token_file: Path) -> list[str]:
    tokens: list[str] = []
    if token_file.exists():
        tokens = [line.strip() for line in token_file.read_text("utf-8").splitlines() if line.strip()]
    if not tokens:
        env_token = os.getenv("EDSTEM_API_TOKEN")
        if env_token:
            tokens = [env_token.strip()]
    if not tokens:
        env_keys = os.getenv("EDSTEM_API_KEYS", "")
        tokens = [key.strip() for key in env_keys.split(",") if key.strip()]
    return tokens


class TokenSession:
    def __init__(self, token: str, delay: float = 0.5, max_retries: int = 8):
        self.token = token.strip()
        self.delay = delay
        self.max_retries = max_retries
        self.last_request = 0.0
        self.session = __import__("requests").Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

    def get(self, url: str, params: dict | None = None, timeout: int = 15) -> dict | None:
        now = time.time()
        if now - self.last_request < self.delay:
            time.sleep(self.delay)
        self.last_request = time.time()

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=timeout)
            except Exception as exc:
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
                print(f"[WARN] HTTP {response.status_code} for {url}")
                return None

            try:
                return response.json()
            except ValueError:
                print(f"[WARN] invalid JSON response for {url}")
                return None

        print(f"[ERROR] failed to fetch {url} after {self.max_retries} retries")
        return None


class ThreadDetailFetcher:
    def __init__(self, tokens: list[str], request_delay: float = 0.5, max_retries: int = 8, max_workers: int = 5):
        if not tokens:
            raise ValueError("No API tokens available.")
        self.sessions = [TokenSession(token, delay=request_delay, max_retries=max_retries) for token in tokens if token.strip()]
        if not self.sessions:
            raise ValueError("No valid API tokens available.")
        self.token_index = 0
        self.max_workers = max_workers

    def next_session(self) -> TokenSession:
        session = self.sessions[self.token_index]
        self.token_index = (self.token_index + 1) % len(self.sessions)
        return session

    def fetch_thread_detail(self, thread_id: int) -> dict | None:
        url = f"https://edstem.org/api/threads/{thread_id}"
        return self.next_session().get(url)

    def fetch_thread_details(self, ids: list[int]) -> list[dict]:
        results: list[dict] = []
        import concurrent.futures
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.fetch_thread_detail, thread_id): thread_id for thread_id in ids}
            for idx, future in enumerate(as_completed(futures), 1):
                thread_id = futures[future]
                result = future.result()
                if result:
                    results.append(result)
                if idx % 50 == 0 or idx == len(futures):
                    print(f"Fetched {idx}/{len(futures)} thread details")
        return results


def user_map(users: list[dict]) -> dict[int, dict]:
    return {user.get("id"): user for user in users if isinstance(user, dict) and user.get("id")}


def document_text(item: dict) -> str:
    return item.get("document") or item.get("content") or ""


def extract_user_info(item: dict, users: dict[int, dict]) -> dict[str, str | bool | None]:
    if item.get("is_anonymous"):
        return {
            "author_name": "Anonymous",
            "author_role": None,
            "author_course_role": None,
            "is_anonymous": True,
        }
    user_id = item.get("user_id")
    user = users.get(user_id, {})
    return {
        "author_name": user.get("name") or item.get("anonymous_id") or "Unknown",
        "author_role": user.get("role"),
        "author_course_role": user.get("course_role"),
        "is_anonymous": bool(item.get("is_anonymous")),
    }


def flatten_replies(items: list[dict], users: dict[int, dict]) -> list[dict]:
    result: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        reply = {
            "id": item.get("id"),
            "parent_id": item.get("parent_id"),
            "type": item.get("type"),
            "kind": item.get("kind"),
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
            "text": document_text(item),
            **extract_user_info(item, users),
        }
        result.append(reply)
        child_comments = item.get("comments") or []
        if child_comments:
            result.extend(flatten_replies(child_comments, users))
    return result


def build_thread_record(thread_detail: dict) -> dict:
    thread = thread_detail.get("thread", {})
    users = user_map(thread_detail.get("users", []))
    question_author = extract_user_info(thread, users)
    record = {
        "thread_id": thread.get("id"),
        "number": thread.get("number"),
        "type": thread.get("type"),
        "title": thread.get("title"),
        "category": thread.get("category"),
        "subcategory": thread.get("subcategory"),
        "subsubcategory": thread.get("subsubcategory"),
        "created_at": thread.get("created_at"),
        "updated_at": thread.get("updated_at"),
        "question": {
            "text": document_text(thread),
            "created_at": thread.get("created_at"),
            **question_author,
        },
        "replies": []
    }

    answers = thread.get("answers") or []
    comments = thread.get("comments") or []
    record["replies"] = flatten_replies(answers + comments, users)
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a simplified Q&A JSON copy from EdStem thread details.")
    parser.add_argument(
        "--threads-summary",
        type=Path,
        default=Path(__file__).resolve().parent / "output2.0" / "threads_partial.json",
        help="Input threads summary JSON file.",
    )
    parser.add_argument(
        "--detail-input",
        type=Path,
        default=None,
        help="Optional input file containing already fetched thread detail objects.",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=Path(__file__).resolve().parent / "api_list.txt",
        help="Token file used to fetch thread details if needed.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output2.0" / "threads_qna.json",
        help="Output JSON file for simplified Q&A.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="Number of parallel fetch workers when downloading thread details.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Maximum number of threads to process for testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_threads = load_json_file(args.threads_summary)
    thread_ids = [thread.get("id") for thread in summary_threads if thread.get("id")]
    if args.max_pages is not None:
        thread_ids = thread_ids[: args.max_pages]

    if args.detail_input and args.detail_input.exists():
        print(f"Loading {args.detail_input} for {len(thread_ids)} thread details")
        details = load_json_file(args.detail_input)
    else:
        tokens = load_tokens(args.token_file)
        if not tokens:
            raise SystemExit("No API tokens found. Set api_list.txt or EDSTEM_API_TOKEN / EDSTEM_API_KEYS.")
        fetcher = ThreadDetailFetcher(tokens=tokens, max_workers=args.max_workers)
        details = fetcher.fetch_thread_details(thread_ids)

    records = [build_thread_record(thread_detail) for thread_detail in details]
    save_json_file(args.output, records)
    print(f"Saved simplified Q&A to {args.output} ({len(records)} threads)")


if __name__ == "__main__":
    main()
