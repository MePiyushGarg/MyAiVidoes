#!/usr/bin/env python3
"""
Emotion-tagged script  ->  8-second Veo clips (your face, new outfit)  ->  one full video.

Folder layout in your repo:
  avatar/            1-3 clear photos of your face (jpg/png)
  script.txt         your script with emotion tags like [excited]
  outfits.txt        (optional) one outfit description per line
  make_video.py      this file
"""
import json
import base64
import mimetypes
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ----------------------------- settings (all overridable by env) -----------------------------
MODEL = os.getenv("VEO_MODEL", "veo-3.1-generate-preview")
ASPECT = os.getenv("ASPECT_RATIO", "16:9")          # reference photos currently work with 16:9
RESOLUTION = os.getenv("RESOLUTION", "720p")        # 720p or 1080p
PERSON_GEN = os.getenv("PERSON_GENERATION", "allow_adult")
SCRIPT_FILE = (os.getenv("SCRIPT_FILE") or "script.txt").strip()
SCRIPT_TEXT = (os.getenv("SCRIPT_TEXT") or "").strip()  # script pasted straight into the run form
AVATAR_DIR = Path(os.getenv("AVATAR_DIR", "avatar"))
OUTFITS_FILE = Path(os.getenv("OUTFITS_FILE", "outfits.txt"))
OUTFIT_MODE = os.getenv("OUTFIT_MODE", "per_clip")  # per_clip | per_video
MAX_WORDS = int(os.getenv("MAX_WORDS_PER_CLIP", "18"))   # ~18 words fits in an 8 sec clip
MAX_CLIPS = int(os.getenv("MAX_CLIPS", "10"))            # safety cap so you never get a surprise bill
RETRIES = int(os.getenv("RETRIES", "3"))
DRY_RUN = os.getenv("DRY_RUN", "false").lower() == "true"
SETTING = os.getenv("SETTING", "a clean, bright room with soft natural light")
VOICE = os.getenv("VOICE_DESC", "a warm, clear, natural voice")
CLIP_SECONDS = 8  # Veo 3.1 with reference photos only supports 8 sec

OUT = Path("output")
CLIPS = OUT / "clips"

DEFAULT_OUTFITS = [
    "a plain white t-shirt and a blue denim jacket",
    "a black hoodie",
    "a navy blue formal blazer over a white shirt",
    "a red casual shirt",
    "a green kurta",
    "a grey sweater",
    "a yellow polo t-shirt",
    "a black leather jacket over a white t-shirt",
    "a light blue checked shirt",
    "a maroon sweatshirt",
    "a cream linen shirt",
    "a dark green bomber jacket",
]

EMOTIONS = {
    "neutral": "natural and friendly",
    "happy": "happy and cheerful, smiling warmly",
    "excited": "very excited and energetic, with a big smile",
    "sad": "sad and emotional, with a softer, slower voice",
    "angry": "angry and intense, with a firm voice",
    "serious": "serious and confident, with a steady voice",
    "calm": "calm, soft and soothing",
    "whisper": "whispering secretively, leaning slightly toward the camera",
    "surprised": "surprised and amazed, with raised eyebrows",
    "curious": "curious and thoughtful",
    "laughing": "laughing naturally while speaking",
    "funny": "playful and humorous, with a smirk",
    "motivated": "inspiring and motivating, strong and passionate",
    "nervous": "nervous and a little hesitant",
}
ALIASES = {
    "whispering": "whisper", "laugh": "laughing", "joy": "happy", "joyful": "happy",
    "shocked": "surprised", "shock": "surprised", "mad": "angry", "sadly": "sad",
    "inspiring": "motivated", "energetic": "excited", "soft": "calm",
}

TAG_RE = re.compile(r"\[([^\]]+)\]")


# ----------------------------- script splitting -----------------------------
def parse_script(text):
    """Return a list of (emotion, text). A tag stays active until the next tag."""
    items, emotion = [], "neutral"
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = TAG_RE.split(line)  # [text, tag, text, tag, text ...]
        for i, part in enumerate(parts):
            if i % 2 == 1:
                emotion = part.strip().lower()
            elif part.strip():
                items.append((emotion, part.strip()))
    return items


def split_long(sentence):
    words = sentence.split()
    if len(words) <= MAX_WORDS:
        return [sentence]
    pieces, cur = [], []
    for w in words:
        cur.append(w)
        at_break = w.endswith((",", ";", ":"))
        if len(cur) >= MAX_WORDS or (len(cur) >= int(MAX_WORDS * 0.6) and at_break):
            pieces.append(" ".join(cur))
            cur = []
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def make_chunks(items):
    """Pack sentences into chunks of <= MAX_WORDS words, never mixing emotions."""
    chunks, cur_text, cur_emo = [], "", None
    for emo, text in items:
        for sent in re.split(r"(?<=[.!?])\s+", text):
            for piece in split_long(sent.strip()):
                if not piece:
                    continue
                n = len(piece.split())
                if cur_text and (emo != cur_emo or len(cur_text.split()) + n > MAX_WORDS):
                    chunks.append((cur_emo, cur_text))
                    cur_text = ""
                cur_text = (cur_text + " " + piece).strip()
                cur_emo = emo
    if cur_text:
        chunks.append((cur_emo, cur_text))
    return chunks


# ----------------------------- prompt -----------------------------
def tone_for(emotion):
    e = emotion.lower().strip().replace(" ", "_")
    e = ALIASES.get(e, e)
    return EMOTIONS.get(e, e)  # unknown tags are used as written, e.g. [dramatic]


def build_prompt(text, emotion, outfit):
    text = text.replace('"', "'")
    return (
        "Photorealistic video of the exact same person shown in the reference photos, "
        "looking straight into the camera and talking to the viewer like a vlogger. "
        "Keep the face, hairstyle and skin tone identical to the reference photos.\n"
        f"Outfit: the person is wearing {outfit}.\n"
        f"Setting: {SETTING}.\n"
        "Camera: medium close-up, steady eye-level shot, no cuts.\n"
        f"Voice: {VOICE}, the same voice in every clip.\n"
        f"Emotion: the person speaks in a {tone_for(emotion)} tone, "
        "with facial expressions and body language that match.\n"
        f'The person says exactly this, and nothing else: "{text}"\n'
        "No subtitles, no captions, no on-screen text, no background music."
    )


# ----------------------------- helpers -----------------------------
def load_outfits():
    if OUTFITS_FILE.exists():
        lines = [l.strip() for l in OUTFITS_FILE.read_text(encoding="utf-8").splitlines()]
        lines = [l for l in lines if l and not l.startswith("#")]
        if lines:
            return lines
    return DEFAULT_OUTFITS


API_BASE = "https://generativelanguage.googleapis.com/v1beta"
API_KEY = os.environ.get("GEMINI_API_KEY", "")
REF_STYLE = os.getenv("REF_STYLE", "bytes")  # how face photos are packed into the request


def api_call(url, body=None, timeout=120):
    """Tiny helper: GET (no body) or POST (JSON body) to the Gemini API. Returns parsed JSON."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    req.add_header("x-goog-api-key", API_KEY)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:800]
        raise RuntimeError(f"HTTP {e.code} from Google: {detail}") from None


def load_reference_images():
    files = sorted(
        p for p in AVATAR_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )[:3]
    if not files:
        sys.exit(f"No photos found. Add 1-3 face photos to the '{AVATAR_DIR}/' folder.")
    refs = []
    for f in files:
        mime = mimetypes.guess_type(f.name)[0] or "image/jpeg"
        refs.append((mime, base64.b64encode(f.read_bytes()).decode("ascii")))
    print(f"Using {len(refs)} reference photo(s): {[f.name for f in files]}")
    return refs


def build_body(prompt, refs, style):
    if style == "bytes":
        def pack(mime, b64):
            return {"bytesBase64Encoded": b64, "mimeType": mime}
    else:
        def pack(mime, b64):
            return {"inlineData": {"mimeType": mime, "data": b64}}
    return {
        "instances": [{
            "prompt": prompt,
            "referenceImages": [{"image": pack(m, b), "referenceType": "asset"} for m, b in refs],
        }],
        "parameters": {
            "aspectRatio": ASPECT,
            "resolution": RESOLUTION,
            "durationSeconds": CLIP_SECONDS,
            "personGeneration": PERSON_GEN,
        },
    }


def generate_clip(prompt, refs, out_path):
    style = REF_STYLE
    last_err = None
    for attempt in range(1, RETRIES + 1):
        try:
            url = f"{API_BASE}/models/{MODEL}:predictLongRunning"
            try:
                op = api_call(url, build_body(prompt, refs, style))
            except RuntimeError as e:
                # If Google rejects the photo format, try the other format once.
                if "HTTP 400" in str(e) and re.search(r"Invalid JSON|Unknown name|inline|bytes", str(e), re.I):
                    style = "inline" if style == "bytes" else "bytes"
                    print(f"  photo format rejected, retrying with '{style}' format")
                    op = api_call(url, build_body(prompt, refs, style))
                else:
                    raise

            name = op["name"]
            deadline = time.time() + 15 * 60
            while not op.get("done"):
                if time.time() > deadline:
                    raise TimeoutError("Veo took longer than 15 minutes")
                time.sleep(10)
                op = api_call(f"{API_BASE}/{name}")

            if "error" in op:
                raise RuntimeError(f"HTTP 400 Veo error: {op['error']}")
            resp = op.get("response", {}).get("generateVideoResponse", {})
            samples = resp.get("generatedSamples") or []
            if not samples:
                reasons = resp.get("raiMediaFilteredReasons") or resp
                raise RuntimeError(f"HTTP 400 No video returned (blocked by safety filter?): {reasons}")

            req = urllib.request.Request(samples[0]["video"]["uri"])
            req.add_header("x-goog-api-key", API_KEY)
            with urllib.request.urlopen(req, timeout=300) as r, open(out_path, "wb") as f:
                f.write(r.read())
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"  attempt {attempt}/{RETRIES} failed: {e}")
            # Request/permission/safety errors will not fix themselves, so stop right away.
            if re.search(r"HTTP (400|401|403|404)", str(e)):
                break
            if attempt < RETRIES:
                time.sleep(20 * attempt)
    raise RuntimeError(f"Clip failed: {last_err}")


def stitch(clip_paths, final_path):
    list_file = OUT / "clips.txt"
    list_file.write_text("".join(f"file '{p.resolve()}'\n" for p in clip_paths))
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(final_path),
        ],
        check=True,
    )


def read_script():
    """Pasted script text wins. Otherwise read the file. If the whole script was
    pasted into the file-name box by mistake, notice that and use it as the script."""
    if SCRIPT_TEXT:
        print("Using the script text pasted into the run form.")
        return SCRIPT_TEXT
    if len(SCRIPT_FILE) > 120 or "[" in SCRIPT_FILE:
        print("The file-name box contained the script itself, so using it as the script text.")
        return SCRIPT_FILE
    path = Path(SCRIPT_FILE)
    if not path.is_file():
        sys.exit(f"Script file '{SCRIPT_FILE}' not found in the repo.")
    return path.read_text(encoding="utf-8")


# ----------------------------- main -----------------------------
def main():
    chunks = make_chunks(parse_script(read_script()))
    if not chunks:
        sys.exit("The script is empty.")
    if len(chunks) > MAX_CLIPS:
        sys.exit(
            f"Script needs {len(chunks)} clips (~{len(chunks) * CLIP_SECONDS}s) but MAX_CLIPS is {MAX_CLIPS}. "
            "Shorten the script or raise MAX_CLIPS to confirm you want to pay for it."
        )

    outfits = load_outfits()
    run_offset = int(os.getenv("GITHUB_RUN_NUMBER", "0"))  # different outfit set each run

    plan = []
    for i, (emo, text) in enumerate(chunks):
        idx = run_offset + (i if OUTFIT_MODE == "per_clip" else 0)
        outfit = outfits[idx % len(outfits)]
        plan.append({"clip": i + 1, "emotion": emo, "outfit": outfit, "text": text,
                     "prompt": build_prompt(text, emo, outfit)})

    OUT.mkdir(exist_ok=True)
    CLIPS.mkdir(exist_ok=True)
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nPlan: {len(plan)} clips x {CLIP_SECONDS}s = ~{len(plan) * CLIP_SECONDS}s video")
    for p in plan:
        print(f"  Clip {p['clip']:02d} | {p['emotion']:<10} | {p['outfit']}\n      \"{p['text']}\"")

    if DRY_RUN:
        print("\nDRY RUN: nothing was generated and nothing was charged.")
        return

    if not API_KEY:
        sys.exit("GEMINI_API_KEY secret is missing. Add it in repo Settings > Secrets and variables > Actions.")
    refs = load_reference_images()

    clip_paths = []
    for p in plan:
        out_path = CLIPS / f"clip_{p['clip']:02d}.mp4"
        clip_paths.append(out_path)
        if out_path.exists():
            print(f"\nClip {p['clip']} already exists, skipping.")
            continue
        print(f"\nGenerating clip {p['clip']}/{len(plan)} ...")
        generate_clip(p["prompt"], refs, out_path)
        print(f"  saved {out_path}")

    final_path = OUT / "final_video.mp4"
    print("\nJoining clips into the full video ...")
    stitch(clip_paths, final_path)
    print(f"Done! -> {final_path}")


if __name__ == "__main__":
    main()
