"""Idempotently download the NLTK resources used by preprocessing."""

from nltk import download


def main() -> int:
    success = True
    for resource in ("punkt_tab", "stopwords"):
        if not download(resource, quiet=False):
            print(f"Missing or failed NLTK resource: {resource}")
            success = False
    if success:
        print("NLTK preprocessing resources are ready.")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
