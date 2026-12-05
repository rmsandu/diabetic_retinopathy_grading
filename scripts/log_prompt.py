"""CLI utility to append structured prompt-history entries to docs/llm_prompts_log.md."""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "docs" / "llm_prompts_log.md"
ENTRY_HEADER_RE = re.compile(r"^### Entry (\d+)\b", re.MULTILINE)


def next_entry_id(log_text: str) -> int:
    """Return the next sequential 1-based entry ID based on existing entries."""
    matches = ENTRY_HEADER_RE.findall(log_text)
    if not matches:
        return 1
    return max(int(m) for m in matches) + 1


def format_entry(
    entry_id: int,
    timestamp: str,
    phase: str,
    tool: str,
    prompt: str,
    adopted: str,
    modified: str,
    discarded: str,
    notes: str | None = None,
) -> str:
    """Format a single markdown prompt log entry."""
    lines = [
        "",
        f"### Entry {entry_id:03d} — {timestamp}",
        f"- **Phase:** {phase}",
        f"- **Tool / Model:** {tool}",
        f"- **Prompt:** `{prompt}`",
        f"- **Adopted:** {adopted}",
        f"- **Modified:** {modified}",
        f"- **Discarded:** {discarded}",
    ]
    if notes:
        lines.append(f"- **Notes:** {notes}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append a prompt decision record to docs/llm_prompts_log.md."
    )
    parser.add_argument("--phase", required=True, help="Project phase (e.g. Setup, Training, UI)")
    parser.add_argument("--tool", default="Antigravity", help="LLM / tool name")
    parser.add_argument("--prompt", required=True, help="Prompt text or summary")
    parser.add_argument("--adopted", default="None", help="What was adopted")
    parser.add_argument("--modified", default="None", help="What was modified and why")
    parser.add_argument("--discarded", default="None", help="What was discarded and why")
    parser.add_argument("--notes", default=None, help="Optional extra rationale or context")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="Path to the markdown log file",
    )
    args = parser.parse_args()

    log_path: Path = args.log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing = log_path.read_text(encoding="utf-8") if log_path.exists() else ""

    entry_id = next_entry_id(existing)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    entry_md = format_entry(
        entry_id=entry_id,
        timestamp=timestamp,
        phase=args.phase,
        tool=args.tool,
        prompt=args.prompt,
        adopted=args.adopted,
        modified=args.modified,
        discarded=args.discarded,
        notes=args.notes,
    )

    with log_path.open("a", encoding="utf-8") as f:
        f.write(entry_md)

    print(f"Logged Entry {entry_id:03d} to {log_path}")


if __name__ == "__main__":
    main()
