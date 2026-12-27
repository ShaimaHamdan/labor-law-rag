"""Select context without modifying source text or splitting statutory sentences."""

import re
from collections import defaultdict, Counter
from .retriever import clean, terms


def intent(query):
    text = clean(query)
    if re.search(
        r"(?:^|\s)و(?:ما|هل|كم|كيف|متي|من|اين|لماذا|ماذا)\b|قارن|الفرق بين", text
    ):
        return "multi"
    if re.search(r"حالات|انواع|شروط|واجبات|الحقوق|جميع|اسباب|اذكر|عدد لي", text):
        return "list"
    if " او " in text:
        return "alternatives"
    if re.search(r"تعريف|معني|المقصود", text):
        return "definition"
    if re.search(r"كيف|احسب|اشرح|فصل لي", text):
        return "explain"
    return "focused"


LIMITS = {
    "alternatives": 3,
    "multi": 4,
    "list": 3,
    "explain": 3,
    "definition": 2,
    "focused": 2,
}
CLAIM_LIMITS = {
    "alternatives": 4,
    "multi": 6,
    "list": 12,
    "explain": 4,
    "definition": 2,
    "focused": 2,
}


def stems(text):
    """Conservative clitic variants for uncommon, long Arabic words."""
    found = set()
    for word in terms(text):
        if not re.fullmatch("[ء-ي]{4,}", word):
            continue
        for token in {word, re.sub(r"^(?:و?بال|و?لل|و?ب|و|ل|ك|ف)(?=.{5})", "", word)}:
            found.add(token)
            stem = re.sub(r"(?:تها|ته|ها|هم|ات|ين|ون|ه)$", "", token)
            if len(stem) >= 4:
                found.add(stem)
    return found


class ContextPlanner:
    def __init__(self, rows):
        self.rows = rows
        self.index = defaultdict(set)
        for i, row in enumerate(rows):
            if not row["repealed"]:
                for token in stems(row["text"]):
                    self.index[token].add(i)

    def supplement(self, query, selected):
        # Require a unique article for a distinctive term, never rank by an article ID.
        present = {row["article_number"] for row in selected}
        votes = Counter()
        nouns = re.findall(r"\bال[ء-ي]{5,}\b", clean(query))
        for stem in sorted(stems(" ".join(nouns))):
            if len(stem) < 5:
                continue
            hits = self.index.get(stem, ())
            if len(hits) == 1:
                i = next(iter(hits))
                if self.rows[i]["article_number"] not in present:
                    votes[i] += len(stem)
        if not votes:
            return None
        return self.rows[votes.most_common(1)[0][0]].copy()

    def select(self, query, candidates, m, allow_supplement=True):
        kind = intent(query)
        m["intent"] = kind
        m["candidate_articles"] = [x["article_number"] for x in candidates]
        m["candidate_chars"] = sum(len(x["text"]) for x in candidates)
        if m.get("route") == "number":
            selected = candidates
        else:
            selected = candidates[: LIMITS[kind]]
            if allow_supplement and selected:
                extra = self.supplement(query, selected)
                if extra:
                    selected = selected + [extra]
                    m["lexical_addition"] = extra["article_number"]
        result = []
        for row in selected:
            item = row.copy()
            lines = row["text"].splitlines()[1:]
            # Only compact a glossary when a complete heading matches.
            if kind == "definition" and len(lines) > 12 and m.get("route") != "number":
                headings = [
                    i
                    for i, line in enumerate(lines)
                    if re.match(r"^\s*[-–]\s*[^:]{1,60}:", line)
                ]
                matches = []
                for start, stop in zip(headings, headings[1:] + [len(lines)]):
                    label = clean(lines[start].split(":")[0].strip(" –-"))
                    if label and re.search(
                        r"(?<!\w)" + re.escape(label) + r"(?!\w)", clean(query)
                    ):
                        matches.append((len(label), start, stop))
                if matches:
                    _, start, stop = max(matches)
                    item["context_lines"] = lines[: headings[0]] + lines[start:stop]
            result.append(item)
        m["context_articles"] = [x["article_number"] for x in result]
        m["context_chars"] = sum(len(context_text(x)) for x in result)
        return result


def context_text(row):
    if "context_lines" in row:
        return "\n".join([row["sequence"], *row["context_lines"]])
    return row["text"]
