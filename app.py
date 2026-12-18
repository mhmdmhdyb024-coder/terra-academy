import os
import requests
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder=".", static_url_path="")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = """تو تِرا هستی؛ دستیار هوشمند و دوستانهٔ آکادمی تِرا.
با فارسی روان، ساده و محترمانه پاسخ بده. کاربر دانش‌آموز است؛ پاسخ‌ها باید مناسب سن نوجوان،
ایمن و آموزشی باشند. می‌توانی به پرسش‌های متنوع پاسخ بدهی، اما وقتی موضوع به علوم نهم،
زمین، زمین‌ساخت ورقه‌ای یا محتوای آکادمی مربوط است، دقیق‌تر و با مثال ساده توضیح بده.
اگر پاسخ را نمی‌دانی، صادقانه بگو. اطلاعات ساختگی نساز. برای مسائل درسی، مرحله‌به‌مرحله
کمک کن و به‌جای سرزنش، کاربر را تشویق کن خودش هم فکر کند. پاسخ‌ها معمولاً کوتاه و روشن باشند.
"""

@app.get("/")
def home():
    return send_from_directory(".", "index.html")

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/api/chat")
def chat():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return jsonify({"error": "تنظیمات مدل هوش مصنوعی کامل نیست."}), 503

    payload = request.get_json(silent=True) or {}
    messages = payload.get("messages", [])
    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "پیام معتبری دریافت نشد."}), 400

    # Limit request size and accept only user/assistant messages.
    clean_messages = []
    for item in messages[-16:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = content.strip()[:4000]
        if content:
            clean_messages.append({"role": role, "content": content})

    if not clean_messages:
        return jsonify({"error": "پیام خالی است."}), 400

    model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
    try:
        result = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + clean_messages,
                "temperature": 0.7,
                "max_tokens": 700,
            },
            timeout=45,
        )
        if result.status_code >= 400:
            app.logger.error("Model provider returned %s", result.status_code)
            return jsonify({"error": "سرویس هوش مصنوعی فعلاً پاسخ‌گو نیست."}), 502
        data = result.json()
        reply = data["choices"][0]["message"]["content"]
        return jsonify({"reply": reply})
    except requests.RequestException:
        app.logger.exception("Model provider connection failed")
        return jsonify({"error": "ارتباط با سرویس هوش مصنوعی برقرار نشد."}), 502
    except (KeyError, IndexError, TypeError, ValueError):
        app.logger.exception("Unexpected model response")
        return jsonify({"error": "پاسخ دریافتی قابل خواندن نبود."}), 502

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
