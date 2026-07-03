#!/usr/bin/env python3
"""
Email Agent — watches a CSV for new rows, drafts a personalized email
for each new row, and sends it automatically via SMTP.

HOW IT WORKS
------------
1. You keep a CSV file (e.g. leads.csv) updated with new rows (name, email, etc).
2. This script polls the file every N seconds.
3. For each row it hasn't seen before, it:
   a. Drafts an email (using the Anthropic API if ANTHROPIC_API_KEY is set,
      otherwise a simple template fill-in).
   b. Sends it via SMTP.
   c. Logs the row as "sent" in sent_log.json so it's never sent twice.

SETUP
-----
1. Install dependencies:
       pip install pandas python-dotenv anthropic

2. Copy .env.example to .env and fill in your details (SMTP + optional API key).

3. Edit config.yaml:
   - Point `csv_path` at your leads/data CSV.
   - Set `email_column` to the column holding the recipient's email.
   - Edit `subject_template` and `body_prompt` / `body_template` to taste.

4. Run once to test:
       python email_agent.py --once --dry-run

   Then, when you're happy:
       python email_agent.py --once

5. To run continuously (checks for new rows every `poll_seconds`):
       python email_agent.py

   Or schedule it with cron (Linux/Mac) / Task Scheduler (Windows) to run
   `python email_agent.py --once` every few minutes instead of running forever.
"""

import argparse
import csv
import json
import os
import smtplib
import ssl
import sys
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

SCRIPT_DIR = Path(__file__).parent
SENT_LOG_PATH = SCRIPT_DIR / "sent_log.json"


# --------------------------------------------------------------------------
# Config & state
# --------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_sent_log() -> dict:
    if SENT_LOG_PATH.exists():
        with open(SENT_LOG_PATH, "r") as f:
            return json.load(f)
    return {}


def save_sent_log(log: dict) -> None:
    with open(SENT_LOG_PATH, "w") as f:
        json.dump(log, f, indent=2)


def row_id(row: dict, config: dict) -> str:
    """Unique key for a row so we don't email the same person twice.
    Uses the configured id_column if present, otherwise the email address."""
    id_col = config.get("id_column")
    if id_col and row.get(id_col):
        return str(row[id_col])
    return str(row[config["email_column"]]).strip().lower()


# --------------------------------------------------------------------------
# Drafting
# --------------------------------------------------------------------------

def draft_with_template(row: dict, config: dict) -> tuple[str, str]:
    """Fill in {column_name} placeholders in the subject/body templates."""
    subject = config["subject_template"].format(**row)
    body = config["body_template"].format(**row)
    return subject, body


def draft_with_ai(row: dict, config: dict) -> tuple[str, str]:
    """Use the Anthropic API to write a personalized email based on the
    row's data and the instructions in config['body_prompt']."""
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    row_summary = "\n".join(f"- {k}: {v}" for k, v in row.items())
    prompt = f"""{config['body_prompt']}

Recipient data:
{row_summary}

Respond ONLY with valid JSON in this exact shape, no other text:
{{"subject": "...", "body": "..."}}
"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(text)
    return data["subject"], data["body"]


def draft_email(row: dict, config: dict) -> tuple[str, str]:
    use_ai = bool(os.environ.get("ANTHROPIC_API_KEY")) and config.get("use_ai_drafting", True)
    if use_ai:
        try:
            return draft_with_ai(row, config)
        except Exception as e:
            print(f"  [!] AI drafting failed ({e}); falling back to template.")
    return draft_with_template(row, config)


# --------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------

def send_email(to_addr: str, subject: str, body: str, config: dict, dry_run: bool = False) -> None:
    from_addr = os.environ["SMTP_FROM"]

    if dry_run:
        print(f"  [DRY RUN] Would send to {to_addr}")
        print(f"  Subject: {subject}")
        print(f"  Body:\n{body}\n")
        return

    msg = MIMEMultipart()
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("SMTP_PORT", "587"))
    username = os.environ.get("SMTP_USERNAME", from_addr)
    password = os.environ["SMTP_PASSWORD"]

    context = ssl.create_default_context()
    with smtplib.SMTP(host, port) as server:
        server.starttls(context=context)
        server.login(username, password)
        server.sendmail(from_addr, to_addr, msg.as_string())

    print(f"  [SENT] {to_addr}")


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def read_csv_rows(csv_path: str) -> list[dict]:
    if not Path(csv_path).exists():
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def process_new_rows(config: dict, dry_run: bool) -> int:
    rows = read_csv_rows(config["csv_path"])
    sent_log = load_sent_log()
    new_count = 0

    for row in rows:
        rid = row_id(row, config)
        if rid in sent_log:
            continue  # already handled

        to_addr = row.get(config["email_column"], "").strip()
        if not to_addr:
            print(f"  [!] Skipping row {rid}: no email address")
            continue

        print(f"New row -> {to_addr}")
        try:
            subject, body = draft_email(row, config)
            send_email(to_addr, subject, body, config, dry_run=dry_run)
            sent_log[rid] = {
                "email": to_addr,
                "subject": subject,
                "sent_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "dry_run": dry_run,
            }
            new_count += 1
        except Exception as e:
            print(f"  [ERROR] Failed to process {to_addr}: {e}")

    if not dry_run:
        save_sent_log(sent_log)
    else:
        print("  (dry run — sent_log.json not updated)")

    return new_count


def main():
    parser = argparse.ArgumentParser(description="Draft and auto-send emails for new CSV rows.")
    parser.add_argument("--config", default=str(SCRIPT_DIR / "config.yaml"))
    parser.add_argument("--once", action="store_true", help="Check once and exit (good for cron).")
    parser.add_argument("--dry-run", action="store_true", help="Draft emails but don't send or log them.")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.once:
        n = process_new_rows(config, dry_run=args.dry_run)
        print(f"Done. {n} email(s) processed.")
        return

    poll_seconds = config.get("poll_seconds", 60)
    print(f"Watching {config['csv_path']} every {poll_seconds}s. Ctrl+C to stop.")
    try:
        while True:
            n = process_new_rows(config, dry_run=args.dry_run)
            if n:
                print(f"Processed {n} new row(s).")
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
