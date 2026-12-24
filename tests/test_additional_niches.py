from datetime import date
from pathlib import Path

import pytest

from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene
from niches.science_space_niche import ScienceSpaceNiche
from niches.topic_rotation import TopicUnavailableError
from pipeline.orchestrator import VideoPipeline
from tests.test_pipeline import FixtureAudioEngine, FixtureChartRenderer, FixtureVideoAssembler


class Response:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_exoplanet_counts_are_grouped_cached_and_exclude_partial_year() -> None:
    year = date.today().year

    class Session:
        calls = 0

        def get(self, url, **kwargs):
            self.calls += 1
            return Response([
                {"disc_year": year - 3, "discoverymethod": "Transit", "planets": 2},
                {"disc_year": year - 2, "discoverymethod": "Radial Velocity", "planets": 3},
                {"disc_year": year - 1, "discoverymethod": "Transit", "planets": 4},
                {"disc_year": year, "discoverymethod": "Transit", "planets": 99},
            ])

    session = Session()
    niche = ScienceSpaceNiche(Settings(_env_file=None), session=session)
    topics = {topic.id: topic for topic in niche.topics()}
    total = niche.fetch_dataset(topics["all"]).series[0].observations
    transit = niche.fetch_dataset(topics["transit"]).series[0].observations

    assert [item.value for item in total] == [2, 3, 4]
    assert [item.value for item in transit] == [2, 0, 4]
    assert total[-1].observed_at == date(year - 1, 12, 31)
    assert session.calls == 1
    niche.begin_run()
    niche.fetch_dataset(topics["all"])
    assert session.calls == 2


def test_solar_activity_uses_noaa_source_and_completed_months() -> None:
    class Session:
        calls = 0

        def get(self, url, **kwargs):
            self.calls += 1
            assert "swpc.noaa.gov" in url
            return Response([
                {"time-tag": "2020-01", "ssn": 2.5},
                {"time-tag": "2020-02", "ssn": -1},
                {"time-tag": date.today().strftime("%Y-%m"), "ssn": 99},
            ])

    session = Session()
    niche = ScienceSpaceNiche(Settings(_env_file=None), session=session)
    topic = next(item for item in niche.topics() if item.id == "solar_sunspots")
    dataset = niche.fetch_dataset(topic)
    assert dataset.title == "Solar Activity"
    assert "NOAA" in dataset.source
    assert [(item.observed_at, item.value) for item in dataset.series[0].observations] == [
        (date(2020, 1, 1), 2.5),
    ]
    niche.fetch_dataset(topic)
    assert session.calls == 1
    niche.begin_run()
    niche.fetch_dataset(topic)
    assert session.calls == 2


def test_solar_activity_rejects_malformed_source() -> None:
    class Session:
        def get(self, url, **kwargs):
            return Response([{"time-tag": "bad", "ssn": 1}])

    niche = ScienceSpaceNiche(Settings(_env_file=None), session=Session())
    with pytest.raises(TopicUnavailableError, match="invalid solar"):
        niche.fetch_dataset(next(item for item in niche.topics() if item.id == "solar_sunspots"))


def test_fireball_reports_validate_cache_and_exclude_current_year() -> None:
    year = date.today().year

    class Session:
        calls = 0

        def get(self, url, **kwargs):
            self.calls += 1
            return Response({
                "signature": {"version": "1.2"}, "count": "3", "fields": ["energy", "date"],
                "data": [["1", f"{year - 3}-01-01 01:02:03"],
                         ["2", f"{year - 1}-02-01 01:02:03"],
                         ["3", f"{year}-01-01 01:02:03"]],
            })

    session = Session()
    niche = ScienceSpaceNiche(Settings(_env_file=None), session=session)
    topic = next(item for item in niche.topics() if item.id == "fireball_reports")
    result = niche.fetch_dataset(topic)
    assert [item.value for item in result.series[0].observations] == [1, 0, 1]
    assert result.series[0].source == "https://cneos.jpl.nasa.gov/fireballs/"
    niche.fetch_dataset(topic)
    assert session.calls == 1
    niche.begin_run()
    niche.fetch_dataset(topic)
    assert session.calls == 2


@pytest.mark.parametrize("payload", [
    {"signature": {"version": "2.0"}, "count": "1", "fields": ["date"], "data": [["2020-01-01 00:00:00"]]},
    {"signature": {"version": "1.2"}, "count": "2", "fields": ["date"], "data": [["2020-01-01 00:00:00"]]},
    {"signature": {"version": "1.2"}, "count": "1", "fields": ["date"], "data": [["invalid"]]},
])
def test_fireball_reports_reject_invalid_source(payload) -> None:
    class Session:
        def get(self, url, **kwargs):
            return Response(payload)

    niche = ScienceSpaceNiche(Settings(_env_file=None), session=Session())
    with pytest.raises(TopicUnavailableError, match="unavailable or invalid"):
        niche.fetch_dataset(next(item for item in niche.topics() if item.id == "fireball_reports"))


def test_space_niche_runs_through_pipeline(tmp_path: Path) -> None:
    class SpaceSession:
        def get(self, url, **kwargs):
            year = date.today().year
            return Response([
                {"disc_year": year - 2, "discoverymethod": "Transit", "planets": 2},
                {"disc_year": year - 1, "discoverymethod": "Transit", "planets": 3},
            ])

    class Writer:
        def generate(self, dataset, persona, video_format="all"):
            return ScriptBlueprint(
                title="Video", hook="A measured observation.",
                scenes=[ScriptScene(
                    title="Source data", narration="A sourced observation.",
                    metric_key=dataset.series[0].key, is_short_highlight=True,
                )],
            )

    class Assembler(FixtureVideoAssembler):
        def assemble(self, *args, **kwargs):
            outputs = super().assemble(*args, **kwargs)
            for path in outputs.values():
                path.write_bytes(b"fixture video")
            return outputs

    class Generator:
        def generate(self, prompt, destination, *, vertical):
            assert vertical
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"fixture video")
            return destination

    settings = Settings(
        _env_file=None,
        output_base_dir=tmp_path, state_dir=tmp_path / "state",
    )
    niche = ScienceSpaceNiche(settings, session=SpaceSession())
    outputs = VideoPipeline(
        niche, settings, script_writer=Writer(), chart_renderer=FixtureChartRenderer(),
        audio_engine=FixtureAudioEngine(), video_assembler=Assembler(), video_generator=Generator(),
    ).run("short")
    assert outputs["short"].is_file()
    assert (outputs["short"].parent / "visuals" / "scene_01.mp4").is_file()
    assert (tmp_path / "state" / "science_space_history.json").is_file()
