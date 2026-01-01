import json
import requests

API_URL = "http://127.0.0.1:8000/api/prompt"

def main():
    print("Type a question (or 'exit'):\n")
    while True:
        q = input("Q> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        r = requests.post(API_URL, json={"question": q}, timeout=180)
        print("\nSTATUS:", r.status_code)

        if r.status_code != 200:
            print(r.text)
            print()
            continue

        data = r.json()
        print(json.dumps(data, indent=2)[:4000])  # prints first ~4000 chars
        print("\nANSWER:\n", data.get("response", ""), "\n")

        ctx = data.get("context", [])
        if ctx:
            print("TOP CONTEXT CHUNKS:")
            for i, c in enumerate(ctx[:3], start=1):
                print(f"\n[{i}] score={c.get('score'):.4f} | talk_id={c.get('talk_id')} | title={c.get('title')}")
                chunk_preview = (c.get("chunk") or "").replace("\n", " ")
                print(chunk_preview[:400] + ("..." if len(chunk_preview) > 400 else ""))
        print("\n" + "-" * 60 + "\n")

if __name__ == "__main__":
    main()
