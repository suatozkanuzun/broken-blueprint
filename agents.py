from utils import generate_script_json


def _as_dict(data) -> dict:
    if isinstance(data, dict):
        return data
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return {"scenes": data} if "narration" in data[0] else data[0]
    return {}


def _as_scenes(data, fallback: list[dict] | None = None) -> list[dict]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        scenes = data.get("scenes")
        if isinstance(scenes, list):
            return scenes
    return fallback or []


def hook_and_title_agent(topic_title: str, is_shorts: bool) -> dict:
    fmt = "35-48s YouTube Shorts" if is_shorts else "8-10 minute engineering documentary"
    prompt = f"""
You are Agent 1: Hook & CTR Strategist for the US YouTube channel 'Broken Blueprint' (engineering disasters & megaproject failures).
Topic: "{topic_title}"
Format: {fmt}

Tasks:
1. Draft 5 distinct, accurate, high-curiosity title ideas (no fake clickbait). For Shorts keep under 58 chars and append #Shorts. For Long keep 50-65 chars.
2. Draft 3 opening 0-3 second hooks that create a sharp contrast (e.g., how a tiny flaw caused a catastrophic failure).
3. Pick the single strongest title and hook.

Return a single JSON object (NOT a list) with keys:
- "winning_title": string
- "winning_hook": string
- "reason": short 1-sentence reason why this pair wins CTR & retention
"""
    data = _as_dict(generate_script_json(prompt))
    return {
        "winning_title": data.get("winning_title") or (f"{topic_title} #Shorts" if is_shorts else topic_title),
        "winning_hook": data.get("winning_hook") or "",
        "reason": data.get("reason") or "",
    }


def writer_agent(topic_title: str, winning_hook: str, is_shorts: bool) -> dict:
    if is_shorts:
        length_rules = (
            "Write a punchy 35-to-48 second YouTube Shorts script (~100-115 words total).\n"
            "Split into 5 to 6 fast-paced scenes.\n"
            "End with a tight teaser telling viewers to watch the full breakdown linked below."
        )
    else:
        length_rules = (
            "Write an original, deeply researched 8-to-10 minute YouTube script (~1,350 words).\n"
            "Cover: (1) Why the megaproject was built, (2) The hidden design/construction flaw, "
            "(3) The failure sequence, (4) Engineering lessons & legacy.\n"
            "Split into 12 to 15 distinct scenes."
        )

    prompt = f"""
You are Agent 2: Senior Engineering Documentary Writer for 'Broken Blueprint'.
Topic: "{topic_title}"
Opening Hook (MUST start Scene 1 with this): "{winning_hook}"

{length_rules}

Rules:
- Rely strictly on verified historical/engineering investigation facts (NTSB, official inquiries).
- Avoid fluff intros ("Hey guys", "Welcome back", "In today's video").
- Short, punchy spoken sentences built for voiceover.

Return a single JSON object (NOT a list) with key:
- "scenes": list of objects {{"narration": string}}
"""
    raw = generate_script_json(prompt)
    return {"scenes": _as_scenes(raw)}


def critic_agent(topic_title: str, draft_scenes: list[dict], is_shorts: bool) -> dict:
    min_max = "5 to 6" if is_shorts else "12 to 15"
    cta_rule = (
        "Add a natural 1-line curiosity subscribe CTA or full-video tease only in the final scene."
        if is_shorts
        else "Weave one brief, natural subscribe CTA mid-video right after a key revelation (never begging)."
    )
    prompt = f"""
You are Agent 3: Retention & Script Critic for 'Broken Blueprint'.
Topic: "{topic_title}"

Review this draft script JSON and aggressively improve it:
{draft_scenes}

Audit checklist:
1. Delete any boring filler, repetitive phrasing, or robotic AI transitions.
2. Keep the first 3 seconds razor sharp.
3. Shorten overly long sentences so the voiceover sounds like a real US documentary host.
4. {cta_rule}
5. Keep scene count at {min_max}.

Return a single JSON object (NOT a list) with keys:
- "scenes": list of improved objects {{"narration": string}}
- "edits_made": short 1-sentence summary of what you tightened
"""
    raw = generate_script_json(prompt)
    data = _as_dict(raw)
    scenes = _as_scenes(raw, fallback=draft_scenes)
    return {"scenes": scenes, "edits_made": data.get("edits_made") or ""}


def director_and_growth_agent(topic_title: str, winning_title: str, scenes: list[dict], is_shorts: bool) -> dict:
    tags_hint = "6-8 English tags" if is_shorts else "10-12 English tags"
    desc_hint = (
        "2 punchy sentences + #Engineering #EngineeringDisaster #Shorts"
        if is_shorts
        else "2 crisp paragraphs summarizing the failure & official engineering lesson + clean hashtags"
    )
    thumb_hint = "max 3 uppercase words contrasting with the title" if not is_shorts else ""
    prompt = f"""
You are Agent 4: Visual Director & YouTube Growth Specialist for 'Broken Blueprint'.
Topic: "{topic_title}"
Title: "{winning_title}"
Final Scenes:
{scenes}

For EVERY scene (same exact order and count), assign:
- "narration": keep the exact narration text unchanged
- "media_type": "broll" (for dynamic motion concepts like wind, steel, water, construction, traffic) or "archival" (for specific historic site/diagram photos). Aim for roughly a 50/50 mix.
- "video_query": 2-3 word concrete English Pixabay stock video query (no brand names, no abstract words)
- "badge": 2-4 word uppercase blueprint label (e.g. "LOAD FAILURE • 1981", "2X STRESS ERROR")

Also produce packaging & growth metadata:
- "description": {desc_hint}
- "tags": list of {tags_hint}
- "thumbnail_text": {thumb_hint}
- "pinned_comment": 1 sharp, open-ended question about the engineering flaw to spark viewer comments

Return a single JSON object (NOT a list) with keys:
"scenes", "description", "tags", "thumbnail_text", "pinned_comment".
"""
    raw = generate_script_json(prompt)
    data = _as_dict(raw)
    return {
        "scenes": _as_scenes(raw, fallback=scenes),
        "description": data.get("description") or f"{topic_title} #Engineering #EngineeringDisaster",
        "tags": data.get("tags") or ["engineering", "engineering disasters", "megaprojects"],
        "thumbnail_text": data.get("thumbnail_text") or "",
        "pinned_comment": data.get("pinned_comment") or "",
    }


def run_agent_pipeline(topic_title: str, is_shorts: bool) -> dict:
    print(f"[Agent 1] Hook & CTR strategist working on: {topic_title}")
    hook_pack = hook_and_title_agent(topic_title, is_shorts=is_shorts)
    print(f"[Agent 1] Selected title: {hook_pack['winning_title']}")

    print("[Agent 2] Documentary writer drafting script...")
    draft = writer_agent(topic_title, hook_pack["winning_hook"], is_shorts=is_shorts)
    draft_scenes = draft.get("scenes") or []
    if not draft_scenes:
        raise RuntimeError("Writer agent returned empty scenes.")

    print("[Agent 3] Critic auditing retention & pacing...")
    edited = critic_agent(topic_title, draft_scenes, is_shorts=is_shorts)
    print(f"[Agent 3] Notes: {edited['edits_made']}")

    print("[Agent 4] Visual director & growth packaging...")
    final_pack = director_and_growth_agent(
        topic_title,
        hook_pack["winning_title"],
        edited["scenes"],
        is_shorts=is_shorts,
    )

    return {
        "title": hook_pack["winning_title"],
        "description": final_pack["description"],
        "tags": final_pack["tags"],
        "thumbnail_text": final_pack["thumbnail_text"],
        "pinned_comment": final_pack["pinned_comment"],
        "scenes": final_pack["scenes"],
    }
