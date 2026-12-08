"""CPU-only Gradio interface for genuine-checker, ready for Hugging Face Spaces."""

import os

# Enforce CPU-only execution for all ML/classification tasks before imports.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import spaces
import gradio as gr
from gradio.routes import App

import app as backend
from ai_client import DEFAULT_MODELS

# Initialize model.pkl (training from data.csv on CPU if missing) and reload ai_config.json.
backend._initialize_state()


@spaces.GPU(duration=5)
def zerogpu_health_probe() -> str:
    """ZeroGPU startup hook required by zero-a10g Spaces; actual inference runs on CPU."""
    return "ZeroGPU worker hook ready (all classification and training tasks run on CPU)."


def _format_status() -> str:
    """Format current model, dataset, and AI fallback status for the UI."""
    status = backend.health()
    usage = backend.get_usage()
    ai_state = "configured" if status["ai_configured"] else "key not set"
    return (
        f"Mode: CPU-only | "
        f"Model loaded: {status['model_loaded']} | "
        f"Checks: {usage['total_requests']} (1:{usage['genuine_count']} / 0:{usage['blocked_count']}) | "
        f"New rows: {status['new_data_rows']}/50 | "
        f"Fallback AI: {status['ai_model']} ({status['ai_provider']}, {ai_state})"
    )


def _format_usage_summary() -> tuple[str, dict]:
    """Return a human-readable usage summary and full usage JSON."""
    u = backend.get_usage()
    src = u["by_source"]
    tok = u["ai_tokens"]
    summary = (
        f"Total Requests: {u['total_requests']} | "
        f"Genuine (1): {u['genuine_count']} | "
        f"Blocked (0): {u['blocked_count']} | "
        f"Genuine Rate: {u['genuine_rate'] * 100:.1f}%\n"
        f"By Source -> rules: {src['rules']}, model: {src['model']}, ai: {src['ai']}, fallback: {src['fallback']}\n"
        f"AI Calls -> succeeded: {u['ai_calls_succeeded']}, failed: {u['ai_calls_failed']} | "
        f"Tokens -> input: {tok['input_tokens']}, output: {tok['output_tokens']}, total: {tok['total_tokens']}\n"
        f"Avg Latency: {u['avg_latency_ms']} ms | New Training Rows: {u['new_data_rows']}/50 | Uptime: {u['uptime_seconds']}s"
    )
    return summary, u


def reset_usage_ui() -> tuple[str, dict, str]:
    """Reset accumulated usage counters from the Gradio UI."""
    backend.reset_usage()
    summary, u = _format_usage_summary()
    return summary, u, _format_status()


def run_check(text: str) -> tuple[str, float, str, dict, str, str]:
    """Classify a single message using the rules -> ML model -> AI fallback pipeline."""
    if not text or not text.strip():
        return (
            "0 — Empty input",
            0.0,
            "rules",
            {"label": 0, "score": 0.0, "source": "rules"},
            "Enter a message to classify.",
            _format_status(),
        )

    result = backend.check_message(backend.CheckRequest(text=text))
    verdict = "1 — Genuine (Reply Needed)" if result.label == 1 else "0 — Spam / Abuse (Ignore)"

    if result.source == "rules":
        explain = "Blocked by deterministic rules (link, <2 chars, mostly symbols, or profanity)."
    elif result.source == "model":
        explain = "Classified directly by CPU TF-IDF + LogisticRegression (high confidence)."
    elif result.source == "ai":
        explain = "ML score was uncertain (0.3 < p < 0.7); AI model decided 1 or 0."
    else:
        err = backend._last_ai_error or "AI unavailable"
        explain = f"ML score was uncertain (0.3 < p < 0.7) and AI call failed ({err}); defaulted safely to 1."

    return (
        verdict,
        result.score,
        result.source,
        {"label": result.label, "score": result.score, "source": result.source},
        explain,
        _format_status(),
    )


def apply_preset(preset_name: str) -> tuple[str, str, str]:
    """Return (provider, base_url, model) for quick provider presets."""
    presets = {
        "Anthropic": ("anthropic", "https://api.anthropic.com", "claude-haiku-5-5"),
        "OpenAI": ("openai", "https://api.openai.com/v1", "gpt-4o-mini"),
        "OpenRouter": ("openai", "https://openrouter.ai/api/v1", "anthropic/claude-3.5-haiku"),
        "Groq": ("openai", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
        "Ollama Local": ("openai", "http://localhost:11434/v1", "llama3.2"),
    }
    return presets.get(preset_name, ("auto", "", "claude-haiku-5-5"))


def fetch_models_ui(provider: str, base_url: str, api_key: str):
    """Fetch available models from the selected API base URL."""
    res = backend.list_ai_models(
        backend.AIModelsRequest(
            provider=provider,  # type: ignore[arg-type]
            base_url=base_url,
            api_key=api_key or None,
        )
    )
    models = res.get("models") or DEFAULT_MODELS
    if res.get("ok"):
        msg = f"Fetched {len(models)} models from endpoint."
    else:
        msg = f"Could not fetch models ({res.get('error', 'unsupported')}); showing defaults."
    return gr.Dropdown(choices=models, value=models[0] if models else "claude-haiku-5-5"), msg


def save_ai_settings_ui(provider: str, base_url: str, model: str, api_key: str) -> tuple[str, str]:
    """Persist AI settings (including API key) so they survive restarts."""
    if not model or not model.strip():
        return "Please select or enter a model name.", _format_status()

    saved = backend.update_ai_config(
        backend.AIConfigUpdate(
            provider=provider,  # type: ignore[arg-type]
            base_url=base_url or "",
            model=model.strip(),
            api_key=api_key if (api_key and api_key.strip()) else None,
        )
    )
    msg = (
        f"Saved AI fallback: {saved.effective_provider} / {saved.model}"
        f"{f' @ {saved.base_url}' if saved.base_url else ''} "
        f"(API key {'configured' if saved.has_api_key else 'not set'})."
    )
    return msg, _format_status()


def test_ai_model_ui(provider: str, base_url: str, model: str, api_key: str, test_text: str) -> str:
    """Test the selected AI endpoint and model directly."""
    if not model or not model.strip():
        return "Please select or enter a model name."
    if not test_text or not test_text.strip():
        return "Please enter a test message."

    res = backend.test_ai_model(
        backend.AITestRequest(
            text=test_text.strip(),
            provider=provider,  # type: ignore[arg-type]
            base_url=base_url,
            model=model.strip(),
            api_key=api_key if (api_key and api_key.strip()) else None,
        )
    )
    if res.get("ok"):
        meaning = "1 (Genuine)" if res["label"] == 1 else "0 (Spam/Abuse)"
        return (
            f"Connected to {res['provider']} ({res['model']}) in {res['latency_ms']} ms -> "
            f"Decision: {meaning}, confident={res['confident']}"
        )
    return f"Test failed for {res['provider']} ({res['model']}) in {res['latency_ms']} ms: {res['error']}"


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    initial_ai = backend.get_ai_config()
    model_choices = list(dict.fromkeys([initial_ai.model, *DEFAULT_MODELS]))

    with gr.Blocks(title="genuine-checker") as blocks:
        gr.Markdown(
            "# genuine-checker\n"
            "Classifies coaching institute bot messages as **1 (Genuine — reply needed)** or "
            "**0 (Spam / Abuse / Links / Gibberish — ignore)**. Runs 100% on **CPU**."
        )
        status_box = gr.Textbox(label="System Status", value=_format_status(), interactive=False)

        with gr.Tab("Message Checker"):
            msg_input = gr.Textbox(
                label="Message Text",
                placeholder="Type a student message in English or Hinglish...",
                lines=3,
            )
            with gr.Row():
                check_btn = gr.Button("Check Message", variant="primary")
                refresh_btn = gr.Button("Refresh Status")
                gpu_probe_btn = gr.Button("Check ZeroGPU Hook")

            with gr.Row():
                verdict_out = gr.Textbox(label="Decision", interactive=False)
                score_out = gr.Number(label="Model Score (p)", interactive=False)
                source_out = gr.Textbox(label="Source", interactive=False)

            explain_out = gr.Textbox(label="Explanation", interactive=False)
            json_out = gr.JSON(label="Raw JSON Output")

            gr.Examples(
                examples=[
                    ["sir rotational motion me moment of inertia kaise yaad rkhe?"],
                    ["bhaiya new dropper batch ki fees kitni h aur scholarship milegi kya"],
                    ["join free telegram channel https://t.me/free_jee_leaks"],
                    ["bh0sd1ke padhana nhi aata"],
                    ["🔥🔥🔥💯"],
                    ["FREE IPHONE 16 WIN NOW DM FAST"],
                ],
                inputs=[msg_input],
            )

            check_btn.click(
                fn=run_check,
                inputs=[msg_input],
                outputs=[verdict_out, score_out, source_out, json_out, explain_out, status_box],
                api_name="check",
            )
            refresh_btn.click(fn=_format_status, inputs=[], outputs=[status_box], api_visibility="private")
            gpu_probe_btn.click(fn=zerogpu_health_probe, inputs=[], outputs=[explain_out], api_visibility="private")

        with gr.Tab("AI Fallback & Test Model"):
            gr.Markdown(
                "Configure the AI model used when the CPU ML model is uncertain (`0.3 < p < 0.7`). "
                "Settings (including your API key) are saved to `ai_config.json`."
            )
            preset_buttons: list[tuple[str, gr.Button]] = []
            with gr.Row():
                for preset in ("Anthropic", "OpenAI", "OpenRouter", "Groq", "Ollama Local"):
                    preset_buttons.append((preset, gr.Button(preset, size="sm")))

            with gr.Row():
                ai_provider = gr.Dropdown(
                    choices=["auto", "anthropic", "openai"],
                    value=initial_ai.provider,
                    label="Protocol / Provider",
                )
                ai_base_url = gr.Textbox(
                    label="API Base URL",
                    value=initial_ai.base_url,
                    placeholder="https://api.anthropic.com or https://openrouter.ai/api/v1",
                )

            with gr.Row():
                ai_api_key = gr.Textbox(
                    label="AI API Key (leave blank to keep saved key)",
                    type="password",
                    placeholder="sk-ant-... / sk-or-... / sk-...",
                )
                ai_model = gr.Dropdown(
                    choices=model_choices,
                    value=initial_ai.model,
                    allow_custom_value=True,
                    label="Model Select (or type custom model ID)",
                )

            ai_test_text = gr.Textbox(
                label="Test Prompt Message",
                value="sir rotational motion me moment of inertia kaise yaad rkhe?",
            )

            with gr.Row():
                fetch_btn = gr.Button("Fetch Models")
                save_btn = gr.Button("Save AI Settings", variant="primary")
                test_btn = gr.Button("Test Model")

            ai_feedback = gr.Textbox(label="AI Status / Test Result", interactive=False)

            for preset_name, preset_btn in preset_buttons:
                preset_btn.click(
                    fn=lambda p=preset_name: apply_preset(p),
                    inputs=[],
                    outputs=[ai_provider, ai_base_url, ai_model],
                    api_visibility="private",
                )

            fetch_btn.click(
                fn=fetch_models_ui,
                inputs=[ai_provider, ai_base_url, ai_api_key],
                outputs=[ai_model, ai_feedback],
                api_visibility="private",
            )
            save_btn.click(
                fn=save_ai_settings_ui,
                inputs=[ai_provider, ai_base_url, ai_model, ai_api_key],
                outputs=[ai_feedback, status_box],
                api_visibility="private",
            )
            test_btn.click(
                fn=test_ai_model_ui,
                inputs=[ai_provider, ai_base_url, ai_model, ai_api_key, ai_test_text],
                outputs=[ai_feedback],
                api_visibility="private",
            )

        with gr.Tab("Usage & API Guide"):
            initial_summary, initial_usage_json = _format_usage_summary()
            usage_summary_box = gr.Textbox(
                label="Live Usage Summary",
                value=initial_summary,
                lines=4,
                interactive=False,
            )
            with gr.Row():
                refresh_usage_btn = gr.Button("Refresh Usage", variant="primary")
                reset_usage_btn = gr.Button("Reset Usage Stats")
            usage_json_box = gr.JSON(label="Detailed Usage Metrics (GET /usage)", value=initial_usage_json)

            gr.Markdown(
                "### API Usage Guide\n"
                "- **Check message**: `POST /check` (header `X-API-Key: <API_KEY>`, body `{\"text\": \"...\"}`)\n"
                "- **Health check**: `GET /health`\n"
                "- **Live usage stats**: `GET /usage`\n"
                "- **Interactive docs**: `/docs`\n\n"
                "**cURL Example:**\n"
                "```bash\n"
                "curl -X POST https://<your-host>/check \\\n"
                "  -H \"Content-Type: application/json\" \\\n"
                "  -H \"X-API-Key: <YOUR_API_KEY>\" \\\n"
                "  -d '{\"text\": \"sir rotational motion me moment of inertia kaise yaad rkhe?\"}'\n"
                "```\n\n"
                "**PHP cURL Example:**\n"
                "```php\n"
                "$ch = curl_init(\"https://<your-host>/check\");\n"
                "curl_setopt_array($ch, [\n"
                "    CURLOPT_POST => true,\n"
                "    CURLOPT_RETURNTRANSFER => true,\n"
                "    CURLOPT_HTTPHEADER => [\"Content-Type: application/json\", \"X-API-Key: <YOUR_API_KEY>\"],\n"
                "    CURLOPT_POSTFIELDS => json_encode([\"text\" => \"sir batch ki fees kitni h?\"]),\n"
                "]);\n"
                "$response = curl_exec($ch);\n"
                "curl_close($ch);\n"
                "```"
            )

            refresh_usage_btn.click(
                fn=_format_usage_summary,
                inputs=[],
                outputs=[usage_summary_box, usage_json_box],
                api_visibility="private",
            )
            reset_usage_btn.click(
                fn=reset_usage_ui,
                inputs=[],
                outputs=[usage_summary_box, usage_json_box, status_box],
                api_visibility="private",
            )

    return blocks


demo = build_demo()

# Attach all FastAPI REST routes (/health, /usage, /check, /ai-*, /ui, /docs) to Gradio's App instance.
server_app = App(docs_url="/docs", redoc_url="/redoc", openapi_url="/openapi.json")
server_app.include_router(backend.router)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", _app=server_app, ssr_mode=False)
