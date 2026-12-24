import re

from core.models import ScriptBlueprint


FOOD_VISUAL_DIRECTION = (
    "Do not depict beef, veal, ox meat, or meat from cattle or calves. "
    "Depict any living cows and oxen respectfully."
)
_BEEFSTEAK_TOMATO = re.compile(r"\bbeefsteak tomato(?:es)?\b", re.IGNORECASE)
_CATTLE_MEAT = re.compile(
    r"\b(?:beef(?:steaks?)?|veal|oxtails?|"
    r"(?:cows?|ox|oxen|calf|calves|cattle|bovine|bulls?|steers?)"
    r"(?:['\u2019]s)?[\s-]+(?:meat|flesh|steaks?)|"
    r"(?:meat|flesh|steaks?)[\s-]+(?:of|from)[\s-]+"
    r"(?:(?:a|an|the)[\s-]+)?(?:cows?|ox|oxen|calf|calves|cattle|bovine|bulls?|steers?))\b",
    re.IGNORECASE,
)


def cattle_meat_term(text: str) -> str | None:
    match = _CATTLE_MEAT.search(_BEEFSTEAK_TOMATO.sub("", text))
    return match.group() if match else None


def cattle_meat_source_term(title: str, text: str) -> str | None:
    lead = re.split(r"(?m)^==\s*[^=\n].*?==\s*$", text, maxsplit=1)[0]
    return cattle_meat_term(f"{title}\n{lead}")


def validate_food_blueprint(blueprint: ScriptBlueprint) -> None:
    texts = [blueprint.title, blueprint.hook]
    for scene in blueprint.scenes:
        texts.extend((scene.title, scene.narration, scene.visual_notes))
    for text in texts:
        term = cattle_meat_term(text)
        if term:
            raise ValueError(f"Food-history script or visual description contains excluded cattle meat term {term!r}.")
