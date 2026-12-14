"""Provide an explicit entry point for obtaining authorized benchmark data.

Planned public API: argument parsing and dataset-specific download functions;
this scaffold does not download data automatically.
"""

from datasets import load_dataset

# Download original LitSearch dataset
print("Downloading LitSearch queries...")
queries = load_dataset(
    "princeton-nlp/LitSearch",
    "query",
    split="full"
)

print("Downloading LitSearch corpus...")
corpus = load_dataset(
    "princeton-nlp/LitSearch",
    "corpus_clean",
    split="full"
)

# Save locally
queries.save_to_disk("data/raw/litsearch/queries")
corpus.save_to_disk("data/raw/litsearch/corpus")

print("Download completed!")
print("Queries:", len(queries))
print("Documents:", len(corpus))