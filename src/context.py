"""Select context without modifying source text or splitting statutory sentences."""

import re
from math import log
from collections import defaultdict, Counter
from .retriever import clean, terms


def is_comparison(query):
    return bool(
        re.search(r"\b(?:و?الفرق|و?قارن|مقارنه|الفروقات|الاختلاف|يفرق)\b", clean(query))
    )


def intent(query):
    text = clean(query)
    listing = re.search(
        r"مبررات|حالات|انواع|شروط|واجبات|الحقوق|جميع|اسباب|اذكر|عدد لي|"
        r"^(?:ما|وش|ايش)(?: هي)? (?:حقوق|مستحقات)(?:ي|نا)?\b",
        text,
    )
    if is_comparison(text) or re.search(
        r"(?:^|\s)و\s*(?:ما|هل|كم|كيف|متي|من|اين|لماذا|ماذا|ايش|وش)\b", text
    ):
        return "multi_list" if listing else "multi"
    if listing:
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
    "multi_list": 4,
    "list": 3,
    "explain": 3,
    "definition": 2,
    "focused": 2,
}
CLAIM_LIMITS = {
    "alternatives": 4,
    "multi": 6,
    "multi_list": 12,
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


# Ignore generic words when deciding whether an entire secondary article is noise.
GENERIC = set(
    "عمل عامل صاحب بعد قبل عند عدم شروط حالات مده استحق يجوز يحق نظام".split()
)


def anchors(text):
    groups = []
    for word in dict.fromkeys(terms(text)):
        if len(word) < 3 or word in GENERIC:
            continue
        forms = {word} | stems(word)
        # Common first-person suffixes in questions, e.g. حضرت and أجري.
        if len(word) >= 4 and word.endswith(("ت", "ي")):
            forms.add(word[:-1])
        groups.append(forms - GENERIC)
    return groups


class ContextPlanner:
    def __init__(self, rows):
        self.rows = rows
        self.index = defaultdict(set)
        self.features = {}
        self.frequency = Counter()
        for i, row in enumerate(rows):
            if not row["repealed"]:
                body = row["text"].partition("\n")[2]
                features = set(terms(body)) | stems(body)
                # Link forms such as إرضاع and رضاعة without rewriting the input.
                features.update(
                    w[1:] for w in tuple(features) if len(w) >= 5 and w.startswith("ا")
                )
                self.features[row["article_number"]] = features
                self.frequency.update(features)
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

    def prepare(self, query, candidates, m, allow_supplement=True):
        """Filter only when there is a clear lexical lead. Never split a provision."""
        rows = self.select(query, candidates, m, allow_supplement)
        m["planned_articles"] = m["context_articles"]
        m["planned_chars"] = m["context_chars"]
        if (
            len(rows) < 2
            or m.get("route") == "number"
            or m["intent"] in {"multi", "multi_list", "definition"}
        ):
            return rows
        groups = anchors(query)

        def overlaps(row):
            features = self.features.get(row["article_number"], set())
            return {
                index: max(
                    log((len(self.rows) + 1) / (1 + self.frequency[t])) for t in matches
                )
                for index, forms in enumerate(groups)
                if (matches := forms & features)
            }

        matches = [overlaps(row) for row in rows]
        scores = [sum(match.values()) for match in matches]
        best = max(scores)
        if best < 4.5:
            return rows
        # A single rare match can outweigh several generic ones. Preserve the
        # semantic leader and well-supported alternatives even in long questions.
        kept = []
        for row, value, match in zip(rows, scores, matches):
            if value < min(4.0, best * 0.65):
                continue
            # In a single question, ignore rows matching only background terms
            # when the first result also matches a distinctive subject.
            if (
                m["intent"] == "focused"
                and scores[0] == best
                and match.keys() < matches[0].keys()
                and best - value >= 5
            ):
                continue
            kept.append(row)
        if rows[0] not in kept:
            if not (m.get("lexical_addition") and not any(scores[:-1])):
                kept.insert(0, rows[0])
        m["context_articles"] = [x["article_number"] for x in kept]
        m["context_chars"] = sum(len(context_text(x)) for x in kept)
        return kept

    def select(self, query, candidates, m, allow_supplement=True):
        kind = intent(query)
        m["intent"] = kind
        m["candidate_articles"] = [x["article_number"] for x in candidates]
        m["candidate_chars"] = sum(len(x["text"]) for x in candidates)
        if m.get("route") == "number":
            selected = candidates
        else:
            # Fusion can place the semantic match behind two lexical hits.
            count = LIMITS[kind]
            if m.get("route") in {"hybrid", "hybrid_fallback"}:
                count = max(count, 3)
            selected = candidates[:count]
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
