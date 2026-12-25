
import json
from pathlib import Path

input_file = Path(
    "data/processed/validated/validated_text.jsonl"
)

rows = []

with input_file.open("r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            record = json.loads(line)
            rows.append(record)

# Sort pages by content length, largest first.
rows.sort(
    key=lambda record: len(record["content"]),
    reverse=True
)

print("\nTOP 10 LONGEST PAGES\n")

for record in rows[:10]:
    print(
        f"Document: {record['document_name']}\n"
        f"Page: {record['page_number']}\n"
        f"Characters: {len(record['content'])}\n"
        f"Category: {record['category']}\n"
    )
    print("-" * 60)
