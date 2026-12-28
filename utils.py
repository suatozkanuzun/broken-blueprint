import asyncio
import json
import math
import os
import re
import struct
import subprocess
import time
import wave
from pathlib import Path

import edge_tts
import requests
import whisper
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageDraw, ImageFont, ImageOps

USER_AGENT = "BrokenBlueprintBot/1.0 (https://github.com/suatozkanuzun; educational-engineering)"


def pick_topic(topics_path: str = "topics.json", state_path: str = "used_topics.json", mode: str = "long") -> dict:
    with open(topics_path, "r", encoding="utf-8") as f:
        topics = json.load(f)

    used = {"long": [], "shorts": []}
    if os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            used = json.load(f)

    used_ids = set(used.get(mode, []))
    for t in topics:
        if t["id"] not in used_ids:
            return t
    return topics[0]


def mark_topic_used(topic_id: int, state_path: str = "used_topics.json", mode: str = "long") -> None:
    used = {"long": [], "shorts": []}
    if os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            used = json.load(f)
    if topic_id not in used.setdefault(mode, []):
        used[mode].append(topic_id)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(used, f, indent=2)


GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS = [
    GEMINI_MODEL,
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
]
_DISCOVERED_MODELS_CACHE: list[str] | None = None


def _discover_live_flash_models(client) -> list[str]:
    global _DISCOVERED_MODELS_CACHE
    if _DISCOVERED_MODELS_CACHE is not None:
        return _DISCOVERED_MODELS_CACHE
    skip_words = ("image", "tts", "audio", "live", "embedding", "imagen", "veo", "robotics", "thinking")
    found: list[str] = []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "").strip()
            low = name.lower()
            if not low.startswith("gemini-") or "flash" not in low:
                continue
            if any(b in low for b in skip_words):
                continue
            methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if methods and not any("generate" in str(a).lower() for a in methods):
                continue
            found.append(name)
        found = sorted(
            dict.fromkeys(found),
            key=lambda s: ("preview" not in s.lower(), "lite" in s.lower(), s),
            reverse=True,
        )
        _DISCOVERED_MODELS_CACHE = found[:6]
        if _DISCOVERED_MODELS_CACHE:
            print(f"[Gemini] Discovered live models: {', '.join(_DISCOVERED_MODELS_CACHE)}")
    except Exception as exc:
        print(f"[Gemini] Could not list models, using defaults: {exc}")
        _DISCOVERED_MODELS_CACHE = []
    return _DISCOVERED_MODELS_CACHE


def generate_script_json(prompt: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing.")
    client = genai.Client(api_key=api_key)
    last_err = None
    candidates = list(GEMINI_FALLBACK_MODELS)
    for attempt in range(4):
        for model_name in list(candidates):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.6,
                    ),
                )
                return json.loads(resp.text)
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if any(k in msg for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded", "500")):
                    print(f"[Gemini] {model_name} busy (attempt {attempt + 1}/4), trying fallback...")
                    continue
                if "404" in msg or "NOT_FOUND" in msg:
                    print(f"[Gemini] {model_name} deprecated, removing...")
                    if model_name in candidates:
                        candidates.remove(model_name)
                    for live_m in _discover_live_flash_models(client):
                        if live_m not in candidates:
                            candidates.append(live_m)
                    continue
                raise
        for live_m in _discover_live_flash_models(client):
            if live_m not in candidates:
                candidates.append(live_m)
        wait_s = 5 * (attempt + 1)
        print(f"[Gemini] All models busy, retrying in {wait_s}s...")
        time.sleep(wait_s)
    raise last_err


def fetch_broll_video(query: str, out_mp4: Path, is_shorts: bool) -> Path | None:
    api_key = os.environ.get("PIXABAY_API_KEY", "").strip()
    if not api_key or not query:
        return None
    try:
        r = requests.get(
            "https://pixabay.com/api/videos/",
            headers={"User-Agent": USER_AGENT},
            params={"key": api_key, "q": query, "safesearch": "true", "per_page": 5},
            timeout=15,
        )
        if r.status_code != 200:
            return None
        for hit in r.json().get("hits", []):
            vids = hit.get("videos", {})
            for tier in ("large", "medium", "small"):
                url = vids.get(tier, {}).get("url")
                if url:
                    dl = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
                    if dl.status_code == 200 and len(dl.content) > 50000:
                        out_mp4.write_bytes(dl.content)
                        return out_mp4
    except Exception:
        return None
    return None

def fetch_licensed_images(wiki_title: str, out_dir: Path, count: int, target_size: tuple[int, int]) -> tuple[list[Path], list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}

    params = {
        "action": "query",
        "titles": wiki_title,
        "prop": "images",
        "imlimit": 50,
        "format": "json",
    }
    r = requests.get("https://en.wikipedia.org/w/api.php", params=params, headers=headers, timeout=20)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})

    file_titles = []
    for page in pages.values():
        for img in page.get("images", []):
            title = img.get("title", "")
            lower = title.lower()
            if lower.endswith((".jpg", ".jpeg", ".png")) and not any(
                bad in lower for bad in ("icon", "logo", "flag", "commons-logo", "wikidata", "edit", "map_of")
            ):
                file_titles.append(title)

    downloaded: list[Path] = []
    attributions: list[str] = []

    for idx, ftitle in enumerate(file_titles):
        if len(downloaded) >= count:
            break
        info_params = {
            "action": "query",
            "titles": ftitle,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "format": "json",
        }
        ir = requests.get("https://en.wikipedia.org/w/api.php", params=info_params, headers=headers, timeout=20)
        if ir.status_code != 200:
            continue
        ipages = ir.json().get("query", {}).get("pages", {})
        for ipage in ipages.values():
            ii = (ipage.get("imageinfo") or [{}])[0]
            width = ii.get("width", 0)
            url = ii.get("url", "")
            if width < 700 or not url:
                continue
            meta = ii.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "Public domain / Wikimedia Commons")
            artist = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "Archive")).strip()

            try:
                img_resp = requests.get(url, headers=headers, timeout=30)
                img_resp.raise_for_status()
                raw_path = out_dir / f"raw_{idx}.img"
                raw_path.write_bytes(img_resp.content)

                final_path = out_dir / f"scene_img_{len(downloaded):02d}.jpg"
                with Image.open(raw_path) as im:
                    im = im.convert("RGB")
                    im = ImageOps.fit(im, target_size, method=Image.Resampling.LANCZOS)
                    im.save(final_path, "JPEG", quality=92)
                raw_path.unlink(missing_ok=True)

                downloaded.append(final_path)
                attributions.append(f"- {ftitle.replace('File:', '')} ({lic}, {artist[:50]})")
            except Exception:
                continue

    if not downloaded:
        raise RuntimeError(f"No suitable Wikimedia images found for '{wiki_title}'.")

    while len(downloaded) < count:
        downloaded.append(downloaded[len(downloaded) % len(downloaded)])

    return downloaded, attributions


async def _tts_async(text: str, out_mp3: Path) -> None:
    voices = ["en-US-AndrewNeural", "en-US-GuyNeural", "en-US-ChristopherNeural", "en-US-JennyNeural"]
    last_err = None
    for attempt in range(4):
        voice = voices[attempt % len(voices)]
        try:
            communicate = edge_tts.Communicate(text, voice, rate="+4%")
            await communicate.save(str(out_mp3))
            return
        except Exception as e:
            last_err = e
            await asyncio.sleep(2 * (attempt + 1))
    raise last_err


def get_media_duration(media_path: Path) -> float:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(probe.stdout.strip())


def synthesize_scene_audio(text: str, out_mp3: Path) -> float:
    asyncio.run(_tts_async(text, out_mp3))
    return get_media_duration(out_mp3)


def generate_documentary_bgm(duration_sec: float, out_wav: Path) -> None:
    """Synthesizes a warm, royalty-free dark documentary ambient bed (no copyright risk)."""
    sr = 22050
    total_samples = int((duration_sec + 1.0) * sr)
    chords = [
        (73.42, 146.83, 220.00, 261.63),
        (58.27, 116.54, 174.61, 233.08),
        (49.00, 98.00, 146.83, 196.00),
        (55.00, 110.00, 164.81, 220.00),
    ]
    chord_len = 8.0

    raw_wav = out_wav.with_suffix(".raw.wav")
    with wave.open(str(raw_wav), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)

        buf = bytearray()
        for n in range(total_samples):
            t = n / sr
            c_idx = int(t // chord_len) % len(chords)
            freqs = chords[c_idx]
            pulse = 0.65 + 0.35 * math.sin(2.0 * math.pi * (65.0 / 60.0) * t)
            val = (
                0.45 * math.sin(2.0 * math.pi * freqs[0] * t)
                + 0.25 * math.sin(2.0 * math.pi * freqs[1] * t)
                + 0.18 * math.sin(2.0 * math.pi * freqs[2] * t) * pulse
                + 0.12 * math.sin(2.0 * math.pi * freqs[3] * t)
            )
            env = 1.0
            if t < 1.5:
                env = t / 1.5
            elif t > duration_sec - 1.5:
                env = max(0.0, (duration_sec - t) / 1.5)
            sample = max(-32767, min(32767, int(val * env * 12000)))
            buf.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(buf))

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_wav),
            "-af", "lowpass=f=380,aecho=0.8:0.88:60:0.35,aresample=44100",
            "-ac", "2", str(out_wav),
        ],
        check=True,
    )
    raw_wav.unlink(missing_ok=True)


def create_lower_third_overlay(badge_text: str, size: tuple[int, int], out_png: Path, is_shorts: bool) -> None:
    w, h = size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    label = (badge_text or "ENGINEERING ANALYSIS").strip().upper()[:42]
    font_size = 34 if is_shorts else 28
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad_x, pad_y = 24, 14
    x0 = 54 if not is_shorts else (w - (tw + pad_x * 2)) // 2
    y0 = h - 170 if not is_shorts else 160
    x1 = x0 + tw + pad_x * 2
    y1 = y0 + th + pad_y * 2

    draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(10, 22, 40, 215), outline=(0, 200, 255, 240), width=3)
    draw.rectangle([x0, y0 + 6, x0 + 8, y1 - 6], fill=(255, 165, 30, 255))
    draw.text((x0 + pad_x + 4, y0 + pad_y - 2), label, font=font, fill=(255, 255, 255, 255))
    overlay.save(out_png, "PNG")


def build_scene_clip(
    visual_path: Path,
    audio_path: Path,
    overlay_png: Path,
    duration: float,
    size: tuple[int, int],
    scene_idx: int,
    out_mp4: Path,
    is_video_broll: bool = False,
) -> None:
    w, h = size
    fps = 30
    frames = max(1, int(round(duration * fps)))

    if is_video_broll:
        filter_complex = (
            f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},vignette=PI/4,format=rgba[bg];"
            f"[2:v]format=rgba[ov];"
            f"[bg][ov]overlay=0:0:enable='between(t,0.2,3.8)',format=yuv420p[v]"
        )
        inputs = ["-stream_loop", "-1", "-i", str(visual_path), "-i", str(audio_path), "-loop", "1", "-i", str(overlay_png)]
    else:
        motion_mode = scene_idx % 4
        if motion_mode == 0:
            zp = f"zoompan=z='min(zoom+0.0007,1.14)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"
        elif motion_mode == 1:
            zp = f"zoompan=z='if(lte(zoom,1.0),1.14,max(1.001,zoom-0.0007))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"
        elif motion_mode == 2:
            zp = f"zoompan=z='1.12':x='(iw-iw/zoom)*(on/{frames})':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"
        else:
            zp = f"zoompan=z='1.12':x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps}"

        filter_complex = (
            f"[0:v]scale={w*2}:{h*2},{zp},vignette=PI/4,format=rgba[bg];"
            f"[2:v]format=rgba[ov];"
            f"[bg][ov]overlay=0:0:enable='between(t,0.2,3.8)',format=yuv420p[v]"
        )
        inputs = ["-loop", "1", "-i", str(visual_path), "-i", str(audio_path), "-loop", "1", "-i", str(overlay_png)]

    subprocess.run(
        [
            "ffmpeg", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.3f}",
            str(out_mp4),
        ],
        check=True,
    )


def _format_ass_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    cs = int((seconds - int(seconds)) * 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def concat_mix_and_subtitle(scene_clips: list[Path], work_dir: Path, out_mp4: Path, is_shorts: bool) -> None:
    concat_txt = work_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in scene_clips), encoding="utf-8")

    merged_mp4 = work_dir / "merged_no_subs.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(merged_mp4)],
        check=True,
    )

    total_dur = get_media_duration(merged_mp4)
    bgm_wav = work_dir / "bgm.wav"
    generate_documentary_bgm(total_dur, bgm_wav)

    audio_wav = work_dir / "full_voice.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(merged_mp4), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(audio_wav)],
        check=True,
    )

    model = whisper.load_model("base.en")
    result = model.transcribe(str(audio_wav), word_timestamps=True)

    play_w, play_h = (1080, 1920) if is_shorts else (1920, 1080)
    font_size = 76 if is_shorts else 52
    margin_v = 320 if is_shorts else 65
    ass_path = work_dir / "captions.ass"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_w}
PlayResY: {play_h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,{font_size},&H00FFFFFF,&H0000D4FF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for seg in result.get("segments", []):
        words = seg.get("words", [])
        if is_shorts and words:
            chunk = []
            for w in words:
                chunk.append(w)
                if len(chunk) == 3:
                    st = _format_ass_time(chunk[0]["start"])
                    en = _format_ass_time(chunk[-1]["end"])
                    txt = " ".join(x["word"].strip() for x in chunk).upper()
                    lines.append(f"Dialogue: 0,{st},{en},Default,,0,0,0,,{txt}\n")
                    chunk = []
            if chunk:
                st = _format_ass_time(chunk[0]["start"])
                en = _format_ass_time(chunk[-1]["end"])
                txt = " ".join(x["word"].strip() for x in chunk).upper()
                lines.append(f"Dialogue: 0,{st},{en},Default,,0,0,0,,{txt}\n")
        else:
            st = _format_ass_time(seg["start"])
            en = _format_ass_time(seg["end"])
            txt = seg["text"].strip().replace("\n", " ")
            if txt:
                lines.append(f"Dialogue: 0,{st},{en},Default,,0,0,0,,{txt}\n")

    ass_path.write_text("".join(lines), encoding="utf-8")

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(merged_mp4),
            "-i", str(bgm_wav),
            "-filter_complex",
            f"[0:v]ass='{ass_path.as_posix()}'[v];"
            f"[1:a]volume=0.14[bgm];"
            f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k",
            str(out_mp4),
        ],
        check=True,
    )


def upload_to_youtube(video_path: Path, title: str, description: str, tags: list[str], publish_at_iso: str | None = None) -> str:
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"].strip(),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"].strip(),
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"].strip(),
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    status_body = {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": False,
    }
    if publish_at_iso:
        status_body["publishAt"] = publish_at_iso

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:15],
            "categoryId": "27",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": status_body,
    }

    media = MediaFileUpload(str(video_path), chunksize=1024 * 1024 * 8, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    return response["id"]
