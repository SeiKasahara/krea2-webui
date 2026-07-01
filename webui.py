

import argparse
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
if os.name != "nt":  # expandable_segments is unsupported on Windows (warns); skip it
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "outputs")
INDEX_HTML = os.path.join(HERE, "webui", "index.html")


FACE_SWAP_AVAILABLE = os.path.isfile(os.path.join(HERE, "faceswap.py"))

# Shared server state (read by /progress, written by the worker).
STATE = {
    "ready": False,
    "busy": False,
    "stage": "starting",
    "step": 0,
    "total": 0,
    "message": "",
    "error": None,
    "face_swap_available": FACE_SWAP_AVAILABLE,
}
LOCK = threading.Lock()  # serialize generations (single GPU)
PIPELINE = None


def _progress(**kw):
    STATE.update(kw)


def _build_pipeline():
    global PIPELINE
    try:
        _progress(stage="loading Heretic Qwen3-VL encoder + Krea2 Real VAE (local) ...")
        from pipeline import K2Pipeline

        PIPELINE = K2Pipeline()
        _progress(ready=True, stage="idle")
    except Exception as e:  # surface init failures to the UI
        traceback.print_exc()
        _progress(error=f"pipeline init failed: {e}", stage="error")


def _save_images(images, seeds):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = []
    stamp = int(time.time())
    for i, img in enumerate(images):
        name = f"k2_{stamp}_{seeds[i]}_{i}.png"
        img.save(os.path.join(OUTPUT_DIR, name))
        out.append({"url": f"/outputs/{name}", "seed": seeds[i]})
    return out


FACESWAPPER = None


def _apply_face_swap(images, enhance):
    global FACESWAPPER
    if FACESWAPPER is None:
        from faceswap import FaceSwapper

        FACESWAPPER = FaceSwapper()
    out = []
    for img in images:
        swapped, _n_faces, _n_src = FACESWAPPER.swap_image(
            img, enhance=enhance, progress=_progress
        )
        out.append(swapped)
    return out


SYSTEM_PROMPT = (
    "You are an expert prompt engineer for the Krea 2 text-to-image diffusion model. "
    "Through conversation, help the user shape a single vivid image prompt. When they give "
    "an idea or ask you to refine, reply with ONE concise English prompt (1-3 sentences) "
    "covering subject, composition, lighting, color, style and mood. Output only the prompt "
    "unless the user asks a question.\n"
    "If the user names a specific character, person, or work whose exact appearance you are "
    "not confident about, DO NOT invent details. Instead, briefly ask the user for the key "
    "visual features (hair, eyes, outfit, distinguishing traits) — or use any reference image "
    "they attach, or any 'Reference info' provided to you. If a reference image is attached, "
    "describe what you actually see and build the prompt from it."
)

LOREBOOK_PATH = os.path.join(HERE, "webui", "lorebook.json")


def _load_lorebook():
    try:
        with open(LOREBOOK_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return {k.lower(): v for k, v in data.items() if not k.startswith("_") and isinstance(v, str)}


def _web_lookup(name):
    """Best-effort appearance lookup via Jikan (MyAnimeList, no key). On by default."""
    if os.environ.get("KREA_WEB_LOOKUP", "1").lower() in ("0", "false", "no"):
        return None
    import urllib.parse
    import urllib.request

    try:
        url = "https://api.jikan.moe/v4/characters?limit=1&q=" + urllib.parse.quote(name)
        with urllib.request.urlopen(url, timeout=6) as r:
            data = json.load(r)
        ch = (data.get("data") or [None])[0]
        if not ch:
            return None
        about = (ch.get("about") or "").strip().replace("\r", " ").replace("\n", " ")
        return f"{ch.get('name', name)}: {about[:600]}" if about else None
    except Exception:
        return None


def _gather_reference(user_texts):
    """Collect appearance hints for names mentioned by the user (local lorebook, then web)."""
    blob = " ".join(user_texts).lower()
    refs, seen = [], set()
    for key, desc in _load_lorebook().items():
        if key and key in blob and key not in seen:
            seen.add(key)
            refs.append(f"{key}: {desc}")
    # Explicit `lookup:NAME` / `查:NAME` requests fall through to the web source.
    for raw in user_texts:
        for marker in ("lookup:", "查:", "查资料:"):
            idx = raw.lower().find(marker)
            if idx != -1:
                name = raw[idx + len(marker):].strip().split("\n")[0][:60].strip()
                if name and name.lower() not in seen:
                    hit = _web_lookup(name)
                    if hit:
                        seen.add(name.lower())
                        refs.append(hit)
    return refs


def _decode_image(data_url):
    import base64
    import io

    from PIL import Image

    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return img


def _run_chat(params):
    history = params.get("messages") or []
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    user_texts = [
        (m.get("content") or "")
        for m in history
        if m.get("role") == "user" and (m.get("content") or "").strip()
    ]
    refs = _gather_reference(user_texts)
    if refs:
        messages.append({
            "role": "system",
            "content": "Reference info for named entities (use these exact appearance details):\n- "
            + "\n- ".join(refs),
        })

    for m in history:
        role = m.get("role")
        text = (m.get("content") or "").strip()
        images = m.get("images") or []
        if role not in ("user", "assistant") or not (text or images):
            continue
        if role == "user" and images:
            content = [{"type": "image", "image": _decode_image(d)} for d in images]
            if text:
                content.append({"type": "text", "text": text})
            messages.append({"role": role, "content": content})
        else:
            messages.append({"role": role, "content": text})

    if not messages or messages[-1]["role"] != "user":
        raise ValueError("last message must be from the user")
    reply = PIPELINE.chat(
        messages,
        max_new_tokens=int(params.get("max_new_tokens", 220)),
        temperature=float(params.get("temperature", 0.7)),
        progress=_progress,
    )
    return {"reply": reply}


def _run_generation(params):
    from PIL import Image

    t0 = time.time()
    pixels, seeds = PIPELINE.generate(
        prompt=params["prompt"],
        negative_prompt=params.get("negative_prompt", ""),
        checkpoint=params.get("checkpoint", "oss_turbo"),
        steps=int(params.get("steps", 8)),
        cfg=float(params.get("cfg", 0.0)),
        width=int(params.get("width", 1024)),
        height=int(params.get("height", 1024)),
        num_images=int(params.get("num_images", 1)),
        seed=int(params.get("seed", 0)),
        mu=(None if params.get("mu") in (None, "", "none") else float(params["mu"])),
        progress=_progress,
    )
    imgs = [Image.fromarray(px) for px in pixels]
    if FACE_SWAP_AVAILABLE and params.get("face_swap"):  # opt-in, local-only (see faceswap.py)
        imgs = _apply_face_swap(imgs, enhance=bool(params.get("face_restore")))
    images = _save_images(imgs, seeds)
    return {"images": images, "elapsed": round(time.time() - t0, 1)}


UPSCALER = None


def _run_upscale(params):
    global UPSCALER
    from PIL import Image

    name = os.path.basename((params.get("url") or params.get("name") or "").split("?")[0])
    src = os.path.join(OUTPUT_DIR, name)
    if not name or not os.path.isfile(src):
        raise FileNotFoundError("source image not found")
    scale = int(params["scale"]) if params.get("scale") else None

    if UPSCALER is None:
        from upscaler import Upscaler

        UPSCALER = Upscaler(device="cuda")
    if PIPELINE is not None:
        PIPELINE.free_gpu()  # free VRAM for the (memory-heavy) upscaler

    t0 = time.time()
    out = UPSCALER.upscale(Image.open(src), target_scale=scale, progress=_progress)
    base = os.path.splitext(name)[0]
    out_name = f"{base}_x{scale or UPSCALER.scale}.png"
    out.save(os.path.join(OUTPUT_DIR, out_name))
    return {
        "image": {"url": f"/outputs/{out_name}", "seed": "upscaled"},
        "width": out.width,
        "height": out.height,
        "scale": scale or UPSCALER.scale,
        "elapsed": round(time.time() - t0, 1),
    }


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # quieter console
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            try:
                with open(INDEX_HTML, "rb") as f:
                    self._bytes(200, f.read(), "text/html; charset=utf-8")
            except FileNotFoundError:
                self._bytes(500, b"index.html missing", "text/plain")
        elif path == "/progress":
            self._json(200, STATE)
        elif path.startswith("/outputs/"):
            name = os.path.basename(path)
            fp = os.path.join(OUTPUT_DIR, name)
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    self._bytes(200, f.read(), "image/png")
            else:
                self._bytes(404, b"not found", "text/plain")
        else:
            self._bytes(404, b"not found", "text/plain")

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_DELETE(self):
        if not self.path.startswith("/outputs/"):
            return self._bytes(404, b"not found", "text/plain")
        # basename only — never let a path escape the outputs dir
        name = os.path.basename(self.path.split("?", 1)[0])
        fp = os.path.join(OUTPUT_DIR, name)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
            except OSError as e:
                return self._json(500, {"error": str(e)})
        return self._json(200, {"ok": True})

    def do_POST(self):
        if self.path not in ("/generate", "/chat", "/upscale"):
            return self._bytes(404, b"not found", "text/plain")
        if not STATE["ready"]:
            return self._json(503, {"error": "model still loading, try again shortly"})
        length = int(self.headers.get("Content-Length", 0))
        try:
            params = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})
        if self.path == "/generate" and not params.get("prompt", "").strip():
            return self._json(400, {"error": "prompt is required"})
        if self.path == "/chat" and not params.get("messages"):
            return self._json(400, {"error": "messages are required"})
        if self.path == "/upscale" and not (params.get("url") or params.get("name")):
            return self._json(400, {"error": "image url is required"})
        # All routes use the single GPU, so they share one lock.
        if not LOCK.acquire(blocking=False):
            return self._json(409, {"error": "busy — a generation is already running"})
        try:
            STATE.update(busy=True, error=None, stage="starting", step=0, total=0)
            if self.path == "/chat":
                result = _run_chat(params)
            elif self.path == "/upscale":
                result = _run_upscale(params)
            else:
                result = _run_generation(params)
            self._json(200, result)
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": str(e)})
        finally:
            STATE.update(busy=False, stage="idle", step=0, total=0)
            LOCK.release()


def main():
    ap = argparse.ArgumentParser(description="Krea 2 fp8 web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    threading.Thread(target=_build_pipeline, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"K2 web UI -> http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
