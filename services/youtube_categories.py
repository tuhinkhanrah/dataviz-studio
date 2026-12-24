from core.niche_policy import get_plugin


class YouTubeCategories:
    def category_for(self, niche: str) -> str:
        return get_plugin(niche).category_id
