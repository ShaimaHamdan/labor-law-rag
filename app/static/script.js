"use strict";

const byId = id => document.getElementById(id);
let context = null;
let busy = false;

function element(tag, text, className) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (className) node.className = className;
    return node;
}

function disclosure(label, text, group) {
    const details = document.createElement("details");
    details.name = group;
    details.append(element("summary", label), element("blockquote", text, "provision"));
    return details;
}

function renderSources(sources, answer) {
    const list = byId("sourceList");
    list.replaceChildren();
    for (const source of sources) {
        const card = element("article", "", "source");
        const title = element("div", "", "source-title");
        const clause = source.clause_number ? "، الفقرة " + source.clause_number : "";
        const guide = source.source_type === "procedure";
        const label = guide ? source.source + " — " + source.sequence
                            : (source.article_number ? "المادة " + source.article_number : source.article);
        title.append(element("strong", "[المصدر " + source.citation + "] " + label + clause));
        if (/^https:\/\/(www\.)?(hrsd|moj)\.gov\.sa\//i.test(source.source_url)) {
            const link = element("a", guide ? "دليل الخدمة الرسمي ↗" : "النص الرسمي ↗");
            link.href = source.source_url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            title.append(link);
        }
        card.append(title);
        if (guide) {
            card.append(element("p", "ملخص محلي لدليل الخدمة، روجع بتاريخ " + source.reviewed, "notice"));
            list.append(card);
            continue;
        }
        const group = "article-" + source.citation;
        // A whole-article citation needs only the full-text disclosure.
        const excerpt = source.evidence?.join("\n");
        const fullBody = source.text?.split(/\r?\n/).slice(1).map(line => line.trim()).join("\n");
        if (excerpt && excerpt !== fullBody) {
            card.append(disclosure("عرض المقتطف المستند إليه", excerpt, group));
        }
        if (source.text && !answer.includes(source.text)) {
            card.append(disclosure("عرض نص المادة بالكامل", source.text, group));
        }
        list.append(card);
    }
    byId("sources").hidden = !sources.length;
}

function showResult(result, reply) {
    context = result.context || null;
    byId("lastTurn").hidden = !reply;
    byId("lastTurn").textContent = reply ? "متابعتك — " + reply : "";
    byId("answerTitle").textContent = result.sources.length ? "الإجابة النظامية" : "توضيح";
    document.querySelector(".answer-text").textContent = result.answer;
    const steps = result.guidance || [];
    byId("guidance").hidden = !steps.length;
    byId("guidance").querySelector("ul").replaceChildren(...steps.map(step => element("li", step)));
    renderSources(result.sources, result.answer);

    byId("prompt").textContent = result.prompt || "متابعة السؤال";
    const options = byId("options");
    options.replaceChildren();
    for (const title of result.options || []) {
        const button = element("button", title);
        button.type = "button";
        button.addEventListener("click", () => askQuestion(title, true));
        options.append(button);
    }
    byId("follow").value = "";
    byId("follow").placeholder = result.prompt ? "اكتب توضيحك أو اختر ردًا" : "مثال: اشرحها باختصار أو اعرض نص المادة";
    byId("followForm").hidden = !context;
    byId("answer").hidden = false;
    byId("answer").focus({ preventScroll: true });
    byId("answer").scrollIntoView({ block: "start" });
}

async function readResult(response) {
    if (!response.ok || !response.body) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error || "تعذّر إكمال الطلب. حاول مرة أخرى.");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value, { stream: !done });
        const lines = buffer.split("\n");
        buffer = done ? "" : lines.pop();
        for (const line of lines) {
            if (!line.trim()) continue;
            const event = JSON.parse(line);
            if (event.type === "progress") {
                byId("loading").style.setProperty("--progress", event.value + "%");
            } else if (event.type === "error") {
                throw new Error(event.error);
            } else if (event.type === "result") {
                return event;
            }
        }
        if (done) throw new Error("انقطع الاتصال قبل اكتمال الرد.");
    }
}

async function askQuestion(input, following) {
    if (busy || (following && !context)) return;
    const question = input.trim();
    const error = byId(following ? "followError" : "error");
    byId("error").style.display = byId("followError").style.display = "none";
    if (!question) {
        error.textContent = "اكتب سؤالك أولًا.";
        error.style.display = "block";
        return;
    }
    busy = true;
    if (!following) clearResult();
    const loading = byId("loading");
    byId(following ? "followForm" : "searchForm").append(loading);
    loading.style.setProperty("--progress", "0%");
    loading.classList.add("is-loading");
    const controls = document.querySelectorAll("button, textarea, input");
    controls.forEach(node => node.disabled = true);
    try {
        const payload = following ? { question, context } : { question };
        const response = await fetch("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        showResult(await readResult(response), following ? question : "");
    } catch (err) {
        error.textContent = err.message;
        error.style.display = "block";
    } finally {
        controls.forEach(node => node.disabled = false);
        loading.classList.remove("is-loading");
        busy = false;
    }
}

function clearResult() {
    context = null;
    byId("answer").hidden = byId("followForm").hidden = true;
    byId("follow").value = "";
    byId("lastTurn").textContent = document.querySelector(".answer-text").textContent = "";
    byId("sourceList").replaceChildren();
    byId("options").replaceChildren();
    byId("guidance").querySelector("ul").replaceChildren();
}

byId("searchForm").addEventListener("submit", event => {
    event.preventDefault();
    askQuestion(byId("question").value, false);
});
byId("followForm").addEventListener("submit", event => {
    event.preventDefault();
    askQuestion(byId("follow").value, true);
});
byId("reset").addEventListener("click", () => {
    clearResult();
    byId("error").style.display = byId("followError").style.display = "none";
    byId("question").value = "";
    byId("question").focus();
});
