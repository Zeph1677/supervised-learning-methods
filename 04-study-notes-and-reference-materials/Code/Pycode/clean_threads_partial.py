import argparse
import json
from pathlib import Path

ESSENTIAL_FIELDS = [
    "id",
    "number",
    "type",
    "title",
    "document",
    "category",
    "subcategory",
    "subsubcategory",
    "created_at",
    "updated_at",
    "reply_count",
    "star_count",
    "vote_count",
    "view_count",
    "unique_view_count",
    "is_answered",
    "is_locked",
    "is_pinned",
    "is_archived",
]

USER_FIELDS = [
    "name",
    "role",
    "course_role",
]


def clean_thread(thread: dict) -> dict:
    result = {key: thread.get(key) for key in ESSENTIAL_FIELDS if key in thread}

    user = thread.get("user")
    if isinstance(user, dict):
        for field in USER_FIELDS:
            if field in user:
                result[f"user_{field}"] = user.get(field)

    # Keep text content and remove verbose markup if available
    if "document" in thread:
        result["document"] = thread.get("document")

    return result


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean EdStem threads_partial output and remove unnecessary table fields.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "output2.0" / "threads_partial.json",
        help="Input JSON file to clean.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output2.0" / "threads_partial_cleaned.json",
        help="Output JSON file for cleaned copy.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_threads = load_json_file(args.input)
    cleaned = [clean_thread(thread) for thread in raw_threads]
    save_json_file(args.output, cleaned)
    print(f"Cleaned {len(cleaned)} threads and saved copy to: {args.output}")


if __name__ == "__main__":
    main()
