
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

METADATA_FILE = (
    ROOT / "data" / "processed" / "embeddings"
    / "chunk_metadata.jsonl"
)

TARGET_CHUNK_IDS = {
    "pumps__ksb_gamma_pump_operation_installation_manual__494ef1b4__p37_t1_chunk_001",
    "pumps__ksb_gamma_pump_operation_installation_manual__494ef1b4_page_37_chunk_003",
    "motors__doe_motor_and_drive_system_sourcebook__f138aefb_page_23_chunk_003",
}

def main() -> None:
    found = set()

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            chunk = json.loads(line)

            if chunk["chunk_id"] in TARGET_CHUNK_IDS:
                found.add(chunk["chunk_id"])

                print("\n" + "=" * 80)
                print("CHUNK ID:", chunk["chunk_id"])
                print("SOURCE:", chunk.get("source_file", "Unknown"))
                print("PAGE:", chunk.get("page_number", "Unknown"))
                print("-" * 80)
                print(chunk["content"])

    print("\n" + "=" * 80)
    print(f"Found {len(found)} of {len(TARGET_CHUNK_IDS)} chunks.")

    missing = TARGET_CHUNK_IDS - found

    if missing:
        print("\nMissing chunk IDs:")
        for chunk_id in sorted(missing):
            print("-", chunk_id)


if __name__ == "__main__":
    main()
