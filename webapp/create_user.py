"""Create or update a login for the web DSS. Passwords are stored only as salted hashes.

Usage:  python webapp/create_user.py <username>
"""
import getpass
import json
import sys
from pathlib import Path

from werkzeug.security import generate_password_hash

USERS_FILE = Path(__file__).parent / "users.json"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python webapp/create_user.py <username>")
    user = sys.argv[1].strip()
    pw = getpass.getpass(f"Password for '{user}': ")
    if len(pw) < 6:
        sys.exit("Use at least 6 characters.")
    if pw != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    users = json.loads(USERS_FILE.read_text()) if USERS_FILE.exists() else {}
    users[user] = generate_password_hash(pw)
    USERS_FILE.write_text(json.dumps(users, indent=2))
    print(f"User '{user}' saved to {USERS_FILE.name}. Start the app with:  python webapp/app.py")


if __name__ == "__main__":
    main()
