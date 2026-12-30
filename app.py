import os
import json
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages")

    if not messages:
        user_message = (data.get("message") or "").strip()
        if not user_message:
            return jsonify({"error": "Message is required."}), 400
        messages = [{"role": "user", "content": user_message}]

    api_key = os.environ.get("GROO_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        return jsonify({"error": "API key not found. Set GROO_API_KEY in environment variables."}), 500

    client = Groq(api_key=api_key)
    conversation = [
        {"role": "system", "content": "You are Tejashwini's GPT, a helpful, clear, and friendly AI assistant."}
    ] + messages

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=conversation,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    yield f"data:{json.dumps(token)}\n\n"
        except Exception as e:
            yield f"data:{json.dumps(f'[Error: {str(e)}]')}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)