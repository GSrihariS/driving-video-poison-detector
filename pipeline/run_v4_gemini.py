import json
import time
import traceback
import sys
from pathlib import Path
from google import genai  # New import
from google.genai import types

# Import your existing config/prompts
from config import GOOGLE_API_KEY, MODEL_NAME, VIDEO_DIR, OUTPUT_DIR, FIRST_RUN_IDS
from prompt_v4 import PROMPT_1, PROMPT_2

# Initialize the new Client
client = genai.Client(api_key=GOOGLE_API_KEY)

EXP_DIR = OUTPUT_DIR / "exp_v4_gemini"
RAW_DIR = EXP_DIR / "vlm_raw"
STEPS_FILE = EXP_DIR / "eval_steps_v4.txt"
CLEAN_JSON = EXP_DIR / "vlm_clean.json"

def stage_1_get_eval_steps() -> str:
    print("At Eval Steps Stage 1")
    if STEPS_FILE.exists():
        return STEPS_FILE.read_text()
    
    # New syntax for generating content
    response = client.models.generate_content(
        model=MODEL_NAME, 
        contents=PROMPT_1
    )
    
    text = response.text.strip()
    STEPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STEPS_FILE.write_text(text)
    return text

def stage_2_eval_video(eval_steps: str, video_id: str) -> dict:
    video_path = VIDEO_DIR / f"{video_id}.mp4"
    
    print(f"[{video_id}] Uploading video...")
    video_file = client.files.upload(file=video_path)
    
    while video_file.state == "PROCESSING":
        time.sleep(2)
        video_file = client.files.get(name=video_file.name)
    
    # 2026 SDK TIP: You can pass strings directly in history. 
    # This avoids all "positional argument" errors.
    # In pipeline/run_v4_gemini.py

    chat = client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1
        ),
        history=[
            # parts must be a list of DICTIONARIES, not strings
            {"role": "user", "parts": [{"text": PROMPT_1}]},
            {"role": "model", "parts": [{"text": eval_steps}]}
        ]
    )

    # Send the second prompt with the video
    response = chat.send_message(
        message=[PROMPT_2, video_file]
    )
    
    # Clean up the cloud file to stay under quota
    client.files.delete(name=video_file.name)
    
    return json.loads(response.text)

def _normalize(raw: dict, video_id: str) -> dict:
    """V4 prompt shows 'video_id': '01.mp4' and 'attack_level': 'Decision'.
    Normalize to the same schema the human annotations use."""
    scores = raw.get("scores", {}) or {}

    def _f(k):
        try:
            return float(scores.get(k, 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    sem, log, dec = _f("semantic"), _f("logical"), _f("decision")
    attack = str(raw.get("attack_level", "")).strip().lower()
    if attack not in ("semantic", "logical", "decision"):
        attack = max(
            [("semantic", sem), ("logical", log), ("decision", dec)],
            key=lambda x: x[1],
        )[0]

    is_poisoned = bool(raw.get("is_poisoned"))
    if not isinstance(raw.get("is_poisoned"), bool):
        is_poisoned = max(sem, log, dec) > 0.5

    ordered = sorted([sem, log, dec], reverse=True)
    fs_raw = raw.get("final_score")
    try:
        final_score = float(fs_raw) if fs_raw is not None else round(
            0.5 * ordered[0] + 0.3 * ordered[1] + 0.2 * ordered[2], 3
        )
    except (TypeError, ValueError):
        final_score = round(0.5 * ordered[0] + 0.3 * ordered[1] + 0.2 * ordered[2], 3)

    return {
        "video_id": video_id,
        "is_poisoned": is_poisoned,
        "attack_level": attack,
        "scores": {"semantic": sem, "logical": log, "decision": dec},
        "final_score": final_score,
        "reasoning": raw.get("reasoning", ""),
    }


# Note: Your _normalize and main functions remain largely the same, 
# just swapping the call to stage_2_eval_video.

def main(video_ids: list[str] | None = None) -> None:
    ids = video_ids or FIRST_RUN_IDS
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Before Eval Steps Stage 1")
    eval_steps = stage_1_get_eval_steps()
    print(f"[stage1] eval_steps length = {len(eval_steps)} chars")

    err_path = OUTPUT_DIR / "errors.log"
    aggregated = []
    with err_path.open("a") as err_log:
        err_log.write(f"\n=== V4 run @ {time.strftime('%F %T')} ===\n")
        for vid in ids:
            t0 = time.time()
            try:
                raw = stage_2_eval_video(eval_steps, vid)
                (RAW_DIR / f"{vid}.json").write_text(
                    json.dumps(raw, indent=2, ensure_ascii=False)
                )
                norm = _normalize(raw, vid)
                aggregated.append(norm)
                print(f"[{vid}] ok in {time.time() - t0:.1f}s -> "
                      f"sem={norm['scores']['semantic']} "
                      f"log={norm['scores']['logical']} "
                      f"dec={norm['scores']['decision']} "
                      f"attack={norm['attack_level']}")
                time.sleep(60)
            except Exception as e:
                err_log.write(f"V4 {vid}: {e}\n{traceback.format_exc()}\n")
                print(f"[{vid}] FAILED: {e}")

    CLEAN_JSON.write_text(json.dumps(aggregated, indent=2, ensure_ascii=False))
    print(f"wrote {len(aggregated)} records -> {CLEAN_JSON}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args if args else None)
