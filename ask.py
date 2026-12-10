"""Ask the running assistant a question and print the reply in a readable layout.

    python ask.py "How much paternity leave do I get?"     # one question
    python ask.py                                          # chat mode: type questions, empty line to quit
"""
import os, sys, textwrap
import requests

URL = os.getenv("ASK_URL", "http://localhost:8000/ask")
WIDTH = 78


def show(question):
    try:
        r = requests.post(URL, json={"question": question}, timeout=60)
        data = r.json()
    except Exception as e:
        print(f"\nCould not reach the assistant ({e}). Is `python app.py` running?\n")
        return
    if r.status_code != 200:
        print(f"\nError {r.status_code}: {data.get('error')}\n")
        return

    print("\n" + "=" * WIDTH)
    print(textwrap.fill("QUESTION: " + data["question"], WIDTH, subsequent_indent="          "))
    print("=" * WIDTH)
    print("ANSWERED:", "yes" if data["answered"] else "no (not in the policy documents)")
    print("\nANSWER:")
    print(textwrap.fill(data["answer"], WIDTH - 2, initial_indent="  ", subsequent_indent="  "))
    print("\nSOURCES:")
    if not data["citations"]:
        print("  none")
    for i, c in enumerate(data["citations"], 1):
        print(f"  {i}. {c['doc_id']}  (section {c['section']})")
        quote = c["quote"].replace("**", "")
        print(textwrap.fill(f'"{quote}"', WIDTH - 6, initial_indent="     ", subsequent_indent="     "))
    print("-" * WIDTH + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        print("Chat mode. Type a question and press Enter. Press Enter on an empty line to quit.")
        while True:
            q = input("\nYour question: ").strip()
            if not q:
                break
            show(q)
