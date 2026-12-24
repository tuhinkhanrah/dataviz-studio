import re

from core.niche_policy import get_plugin

EXISTING_HASHTAG_PATTERN = re.compile(r"(?<![\w/#])#[\w]+")


def append_video_hashtags(niche: str, title: str, description: str) -> str:
    plugin = get_plugin(niche)
    text = f"{title}\n{description}"
    existing = {tag.casefold() for tag in EXISTING_HASHTAG_PATTERN.findall(text)}
    additions = []
    candidates = [
        topic.tag for topic in plugin.hashtag_topics
        if any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) for term in topic.terms)
    ] + plugin.hashtags
    for tag in candidates:
        if len(existing) >= 3:
            break
        if tag.casefold() not in existing:
            additions.append(tag)
            existing.add(tag.casefold())
    if not additions:
        return description
    updated = description + ("\n\n" if description else "") + " ".join(additions)
    if len(updated) > 5000:
        raise ValueError("Video description with hashtags exceeds YouTube's 5,000-character limit.")
    return updated
