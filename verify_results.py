"""Check the exact published experiment archive without rerunning the solvers."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    records = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    errors = []
    for line in records:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(name)
    if errors:
        raise SystemExit("Missing or changed files:\n" + "\n".join(errors))
    print(f"SHA-256 verified for {len(records)} files.")


if __name__ == "__main__":
    main()
