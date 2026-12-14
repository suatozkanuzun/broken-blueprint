import asyncio
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import edge_tts
import requests
import whisper
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageOps

USER_AGENT = "DisasterVaultBot/1.0 (https://github.com/suatozkanuzun; educational-engineering)"
GEMINI_MODEL = "gemini-3.5-flash-lite"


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


def generate_script_json(prompt: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.6,
        ),
    )
    return json.loads(response.text)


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


def synthesize_scene_audio(text: str, out_mp3: Path) -> float:
    asyncio.run(_tts_async(text, out_mp3))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(out_mp3),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(probe.stdout.strip())


def build_scene_clip(image_path: Path, audio_path: Path, duration: float, size: tuple[int, int], out_mp4: Path) -> None:
    w, h = size
    fps = 30
    frames = max(1, int(round(duration * fps)))
    vf = (
        f"scale={w*2}:{h*2},"
        f"zoompan=z='min(zoom+0.0006,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={frames}:s={w}x{h}:fps={fps},format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(image_path),
            "-i",
            str(audio_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{duration:.3f}",
            str(out_mp4),
        ],
        check=True,
    )


def _format_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    hrs, ms = divmod(ms, 3600000)
    mins, ms = divmod(ms, 60000)
    secs, ms = divmod(ms, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def concat_and_burn_subtitles(scene_clips: list[Path], work_dir: Path, out_mp4: Path, is_shorts: bool) -> None:
    concat_txt = work_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in scene_clips), encoding="utf-8")

    merged_mp4 = work_dir / "merged_no_subs.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(merged_mp4)],
        check=True,
    )

    audio_wav = work_dir / "full_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(merged_mp4), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(audio_wav)],
        check=True,
    )

    model = whisper.load_model("base.en")
    result = model.transcribe(str(audio_wav), word_timestamps=False)

    srt_path = work_dir / "captions.srt"
    lines = []
    for idx, seg in enumerate(result.get("segments", []), start=1):
        lines.append(f"{idx}\n{_format_srt_time(seg['start'])} --> {_format_srt_time(seg['end'])}\n{seg['text'].strip()}\n")
    srt_path.write_text("\n".join(lines), encoding="utf-8")

    font_size = 18 if is_shorts else 14
    margin_v = 75 if is_shorts else 30
    style = f"FontName=DejaVu Sans,FontSize={font_size},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Alignment=2,MarginV={margin_v}"
    sub_filter = f"subtitles='{srt_path.as_posix()}':force_style='{style}'"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(merged_mp4),
            "-vf",
            sub_filter,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "copy",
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
