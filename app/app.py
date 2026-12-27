import json
import queue
import secrets
import threading
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    stream_with_context,
)
import sys
from pathlib import Path
from itsdangerous import BadData, URLSafeTimedSerializer

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag_query import SETTINGS, rag_query
from src.conversation import answer_turn

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16384
slots = threading.BoundedSemaphore(2)
# No transcript, per-user server memory or shared conversation cookies.
turns = URLSafeTimedSerializer(secrets.token_bytes(32), salt="labor-law-v7")


@app.route("/ask", methods=["POST"])
def ask():

    data = request.get_json(silent=True)
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("question"), str)
        or len(data["question"]) > 1500
    ):
        return jsonify(error="أدخل سؤالاً حتى 1500 حرف."), 400

    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "الرجاء إدخال سؤال."}), 400

    context = None
    if "context" in data:
        token = data["context"]
        if not isinstance(token, str) or len(token) > 512:
            return jsonify(error="سياق المتابعة غير صالح."), 400
        try:
            context = turns.loads(token, max_age=900)
        except BadData:
            return (
                jsonify(
                    error="انتهت صلاحية المتابعة أو تغيّر السياق. ابدأ سؤالًا جديدًا."
                ),
                400,
            )

    if not slots.acquire(blocking=False):
        return jsonify(error="الخدمة مشغولة، حاول لاحقاً."), 429

    events = queue.Queue()

    def report(progress):
        events.put({"type": "progress", "value": progress})

    events.put({"type": "progress", "value": 0})
    outcome = {}

    def run_query():
        try:
            result = answer_turn(
                lambda query: rag_query(query, progress_callback=report),
                question,
                context,
                quotes_only=SETTINGS.quotes_only,
            )
            if "context" in result:
                result["context"] = turns.dumps(result["context"])
            outcome["result"] = result
        except Exception:
            outcome["error"] = "تعذر تنفيذ الطلب. تحقق من تشغيل Ollama وملفات الفهرس."
        finally:
            slots.release()
            events.put(None)

    try:
        threading.Thread(target=run_query, daemon=True).start()
    except RuntimeError:
        slots.release()
        return jsonify(error="الخدمة مشغولة"), 503

    def generate():
        while True:
            event = events.get()
            if event is None:
                break
            yield json.dumps(event, ensure_ascii=False) + "\n"

        if "error" in outcome:
            yield json.dumps(
                {"type": "error", "error": outcome["error"]}, ensure_ascii=False
            ) + "\n"
            return

        yield json.dumps(
            {"type": "result", **outcome["result"]},
            ensure_ascii=False,
        ) + "\n"

    return Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


@app.route("/")
def home():

    return render_template("index.html")


if __name__ == "__main__":

    app.run(host="127.0.0.1", port=5000, debug=False)
