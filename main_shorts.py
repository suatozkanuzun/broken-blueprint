import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from utils import (
    build_scene_clip,
    concat_and_burn_subtitles,
    fetch_licensed_images,
    generate_script_json,
    mark_topic_used,
    pick_topic,
    synthesize_scene_audio,
    upload_to_youtube,
)


def next_publish_iso_utc(hour_utc: int, minute_utc: int = 0) -> str:
    now = datetime.now(timezone.utc)
    target = now.replace(hour=hour_utc, minute=minute_utc, second=0, microsecond=0)
    if target <= now + timedelta(minutes=10):
        target += timedelta(days=1)
    return target.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_shorts_video() -> None:
    topic = pick_topic(mode="shorts")
    dist_dir = Path("dist")
    work_dir = Path("work_shorts")
    dist_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    prompt = f"""
You are a viral US YouTube Shorts scriptwriter specializing in engineering disasters.
Write a punchy 35-to-48 second YouTube Shorts script (~100-115 words total) about:
"{topic['title']}"

Rules:
- First sentence (0-3s) must be a gripping contrast hook showing how a tiny flaw caused a massive failure.
- Focus on the single most fascinating engineering mechanism behind the failure.
- Final sentence must tease the full technical story and naturally direct viewers to the full breakdown linked below.
- Split into 5 to 6 short, fast-paced scenes.
- Return valid JSON with keys:
  "title": string (max 60 chars + #Shorts),
  "description": string (2 sentences + clean hashtags #Engineering #EngineeringDisaster #Shorts),
  "tags": list of 6-8 English tags,
  "scenes": list of objects {{"narration": string}}
"""
    script = generate_script_json(prompt)
    scenes = script["scenes"]

    images, attributions = fetch_licensed_images(
        wiki_title=topic["wiki_query"],
        out_dir=work_dir / "images",
        count=len(scenes),
        target_size=(1080, 1920),
    )

    scene_clips = []
    for idx, scene in enumerate(scenes):
        mp3_path = work_dir / f"scene_{idx:02d}.mp3"
        mp4_path = work_dir / f"scene_{idx:02d}.mp4"
        duration = synthesize_scene_audio(scene["narration"], mp3_path)
        build_scene_clip(images[idx], mp3_path, duration, (1080, 1920), mp4_path)
        scene_clips.append(mp4_path)

    final_mp4 = dist_dir / "shorts_video.mp4"
    concat_and_burn_subtitles(scene_clips, work_dir, final_mp4, is_shorts=True)

    full_desc = (
        script["description"].strip()
        + "\n\nImage Credits (Wikimedia Commons / Public Domain):\n"
        + "\n".join(attributions)
    )
    meta = {
        "topic_id": topic["id"],
        "title": script["title"],
        "description": full_desc,
        "tags": script.get("tags", ["engineering", "shorts"]),
    }
    (dist_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built Shorts video: {final_mp4} | Topic: {topic['title']}")


def upload_shorts_video() -> None:
    dist_dir = Path("dist")
    meta = json.loads((dist_dir / "metadata.json").read_text(encoding="utf-8"))
    # 00:00 UTC = 03:00 TR (19:00 New York EST winter time)
    publish_at = next_publish_iso_utc(hour_utc=0, minute_utc=0)
    video_id = upload_to_youtube(
        video_path=dist_dir / "shorts_video.mp4",
        title=meta["title"],
        description=meta["description"],
        tags=meta["tags"],
        publish_at_iso=publish_at,
    )
    mark_topic_used(meta["topic_id"], mode="shorts")
    print(f"Uploaded Shorts ID={video_id}, scheduled for {publish_at}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["build", "upload"], required=True)
    args = parser.parse_args()
    if args.mode == "build":
        build_shorts_video()
    else:
        upload_shorts_video()
