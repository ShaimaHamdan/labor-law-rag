"""Check the five README examples through the local web endpoint."""

import json

from app.app import app

EXAMPLES = (
    ("نص المادة 107", ["107"]),
    ("ما مدة التجربة وهل يجوز تكرارها؟", ["53", "54"]),
    ("هل أقدر آخذ إجازة بدون أجر؟", ["116"]),
    ("هل يحق لي التغيب للبحث عن وظيفة خلال فترة الإشعار؟", ["78"]),
    ("كيف أطلب شهادة خدمة بعد نهاية العقد؟", ["64"]),
)


def check_example(client, question, expected):
    response = client.post("/ask", json={"question": question})
    if response.status_code != 200:
        return False
    result = json.loads(response.data.splitlines()[-1])
    if result.get("type") != "result":
        return False
    sources = result["sources"]
    if [s["article_number"] for s in sources] != expected:
        return False
    for i, source in enumerate(sources, 1):
        if source["citation"] != i or f"[المصدر {i}]" not in result["answer"]:
            return False
        quotes = source.get("evidence", [source["text"]])
        if not quotes or not all(
            p.strip() and p in source["text"] and p in result["answer"] for p in quotes
        ):
            return False
    return True


if __name__ == "__main__":
    passed = 0
    with app.test_client() as client:
        for question, expected in EXAMPLES:
            ok = check_example(client, question, expected)
            print("PASS" if ok else "FAIL", ", ".join(expected), question)
            passed += ok
    print(f"{passed}/{len(EXAMPLES)}")
    raise SystemExit(int(passed != len(EXAMPLES)))
