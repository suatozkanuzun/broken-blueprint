import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agents import run_agent_pipeline
from utils import (
    build_scene_clip,
    concat_mix_and_subtitle,
    create_lower_third_overlay,
    fetch_broll_video,
    fetch_licensed_images,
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


def build_long_video() -> None:
    topic = pick_topic(mode="long")
    dist_dir = Path("dist")
    work_dir = Path("work_long")
    dist_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    script = run_agent_pipeline(topic["title"], is_shorts=False)
    scenes = script["scenes"]

    images, attributions = fetch_licensed_images(
        wiki_title=topic["wiki_query"],
        out_dir=work_dir / "images",
        count=len(scenes),
        target_size=(1920, 1080),
    )

    scene_clips = []
    for idx, scene in enumerate(scenes):
        mp3_path = work_dir / f"scene_{idx:02d}.mp3"
        ov_path = work_dir / f"overlay_{idx:02d}.png"
        mp4_path = work_dir / f"scene_{idx:02d}.mp4"
        duration = synthesize_scene_audio(scene["narration"], mp3_path)
        create_lower_third_overlay(scene.get("badge", topic["title"]), (1920, 1080), ov_path, is_shorts=False)

        wants_broll = scene.get("media_type", "broll" if idx % 2 == 0 else "archival") == "broll"
        broll = (
            fetch_broll_video(scene.get("video_query", ""), work_dir / f"broll_{idx:02d}.mp4", is_shorts=False)
            if wants_broll
            else None
        )

        if broll is not None:
            build_scene_clip(broll, mp3_path, ov_path, duration, (1920, 1080), idx, mp4_path, is_video_broll=True)
        else:
            build_scene_clip(images[idx], mp3_path, ov_path, duration, (1920, 1080), idx, mp4_path, is_video_broll=False)
        scene_clips.append(mp4_path)

    final_mp4 = dist_dir / "long_video.mp4"
    concat_mix_and_subtitle(scene_clips, work_dir, final_mp4, is_shorts=False)

    full_desc = (
        script["description"].strip()
        + "\n\nImage Credits (Wikimedia Commons / Public Domain):\n"
        + "\n".join(attributions)
    )
    meta = {
        "topic_id": topic["id"],
        "title": script["title"],
        "description": full_desc,
        "tags": script.get("tags", ["engineering", "engineering disasters"]),
        "thumbnail_text": script.get("thumbnail_text", ""),
        "pinned_comment": script.get("pinned_comment", ""),
    }
    (dist_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built long video: {final_mp4} | Topic: {topic['title']}")
    if meta["thumbnail_text"]:
        print(f"Suggested Thumbnail Text: {meta['thumbnail_text']}")
    if meta["pinned_comment"]:
        print(f"Suggested Pinned Comment: {meta['pinned_comment']}")


def upload_long_video() -> None:
    dist_dir = Path("dist")
    meta = json.loads((dist_dir / "metadata.json").read_text(encoding="utf-8"))
    publish_at = next_publish_iso_utc(hour_utc=20, minute_utc=0)
    video_id = upload_to_youtube(
        video_path=dist_dir / "long_video.mp4",
        title=meta["title"],
        description=meta["description"],
        tags=meta["tags"],
        publish_at_iso=publish_at,
    )
    mark_topic_used(meta["topic_id"], mode="long")
    print(f"Uploaded long video ID={video_id}, scheduled for {publish_at}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["build", "upload"], required=True)
    args = parser.parse_args()
    if args.mode == "build":
        build_long_video()
    else:
        upload_long_video()
