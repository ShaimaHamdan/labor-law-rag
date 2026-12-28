"""Check complete Arabic replies through Flask, including colloquial wording."""

import json

from app.app import app
from .examples import check_example

OVERVIEW = ["88", "84", "111", "64"]
RESIGNED = ["88", "85", "87", "111", "64"]
CASES = (
    ("ايش حقوق العامل عن انتهاء العمل؟", OVERVIEW),
    ("ما هي حقوق العامل عند انتهاء علاقة العمل؟", OVERVIEW),
    ("وش حقوقي إذا خلص عقدي؟", OVERVIEW),
    ("وش حقوقي لمن ينتهي عقدي؟", OVERVIEW),
    ("انتهى عقدي، ايش مستحقاتي؟", OVERVIEW),
    ("عند انتهاء عقد العمل ما حقوق الموظفة؟", OVERVIEW),
    ("السلام عليكم، لو سمحت أبغى أعرف وش لي إذا خلص عقدي؟", OVERVIEW),
    ("إيش هي حقوق العامل بعد نهاية الخدمة في نظام العمل السعودي؟", OVERVIEW),
    ("وش حقوقي لو استقلت؟", RESIGNED),
    ("استقلت، إيش حقوقي؟", RESIGNED),
    ("متى تنزل مستحقاتي بعد ما ينتهي عقدي؟", ["88"]),
    ("وش يصير برصيد إجازاتي إذا خلص عقدي؟", ["111"]),
    ("كم مكافأتي لو استقلت؟", ["85", "87", "84"]),
)

EXCERPTS = (
    ("كيف تنحسب مكافأة نهاية الخدمة؟", ["84"]),
    ("كم يوم اجازتي السنويه؟", ["109"]),
    ("ممكن أعرف كم مدة إجازة مرضية؟", ["117"]),
    ("كيف يحسبون الأوفرتايم؟", ["107"]),
    ("كم شهر التجربة؟", ["53"]),
    ("أبغى إجازة بدون راتب", ["116"]),
    ("شلون أطلع شهادة خدمة بعد ما خلص عقدي؟", ["64"]),
    ("أقدر أغيب عشان أدور وظيفة في فترة الإشعار؟", ["78"]),
)


def check_rights(client, question, expected):
    response = client.post("/ask", json={"question": question})
    if response.status_code != 200:
        return False
    result = json.loads(response.data.splitlines()[-1])
    if result.get("type") != "result" or not result.get("answer"):
        return False
    sources = result["sources"]
    if [s["article_number"] for s in sources] != expected:
        return False
    for i, s in enumerate(sources, 1):
        if (
            s["citation"] != i
            or f"[المصدر {i}]" not in result["answer"]
            or not s.get("evidence")
            or not all(line in s["text"] for line in s["evidence"])
            or not s["source_url"].startswith("https://www.hrsd.gov.sa/")
        ):
            return False
    return True


if __name__ == "__main__":
    passed = 0
    with app.test_client() as client:
        for cases, check in ((CASES, check_rights), (EXCERPTS, check_example)):
            for question, expected in cases:
                ok = check(client, question, expected)
                print("PASS" if ok else "FAIL", ", ".join(expected), question)
                passed += ok
    total = len(CASES) + len(EXCERPTS)
    print(f"{passed}/{total}")
    raise SystemExit(int(passed != total))
