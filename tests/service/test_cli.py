"""Task 10: the ``cs`` command."""

import datetime as dt
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from livesplitter import pipeline
from livesplitter.config import Settings
from livesplitter.export import layout
from livesplitter.models import Priors
from livesplitter.service.cli import app, plan_from_cue
from tests.service.conftest import FakePipeline, media
from tests.synth import have_ffmpeg

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")
runner = CliRunner()


@pytest.fixture
def env(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in ("input_dir", "output_dir", "config_dir", "work_dir"):
        monkeypatch.setenv(f"CS_{name.upper()}", str(getattr(settings, name)))
    return settings


def test_split_prints_the_plan_and_saves_it_without_auto(env: Settings, fake: FakePipeline,
                                                         monkeypatch) -> None:  # fmt: skip
    seen = {}

    def analyze(job, settings, priors=None):
        seen["job"] = job
        (settings.work_dir / job.id).mkdir(parents=True, exist_ok=True)
        return fake.analyze.__func__(fake, job, settings, priors)  # type: ignore[attr-defined]

    monkeypatch.setattr(pipeline, "analyze", analyze)
    monkeypatch.setattr(fake, "_check", lambda *_a: None)
    src = media(env.input_dir)
    r = runner.invoke(app, ["split", str(src), "--artist", "Them", "--date", "2024-05-17"])
    assert r.exit_code == 0, r.output
    assert "One" in r.output and "Not exported" in r.output
    job = seen["job"]
    assert job.overrides.artist == "Them" and job.overrides.date == dt.date(2024, 5, 17)
    saved = env.work_dir / job.id / "plan.json"
    assert json.loads(saved.read_text())["segments"][1]["title"] == "Two"


def test_split_auto_exports(env: Settings, fake: FakePipeline, monkeypatch,
                            tmp_path: Path) -> None:  # fmt: skip
    monkeypatch.setattr(fake, "_check", lambda *_a: None)
    src = media(env.input_dir)
    out = tmp_path / "lib"
    r = runner.invoke(app, ["split", str(src), "--auto", "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert str(out / "The Band" / "album" / "01 - One.flac") in r.output  # into --out


def test_split_uses_the_threshold_saved_in_the_ui(env: Settings, fake: FakePipeline,
                                                  monkeypatch) -> None:  # fmt: skip
    from livesplitter.service import prefs

    monkeypatch.setattr(fake, "_check", lambda *_a: None)
    prefs.save(env, prefs.Prefs(auto_export_min_confidence=0.5))  # FakePipeline: 0.9
    r = runner.invoke(app, ["split", str(media(env.input_dir))])
    assert r.exit_code == 0, r.output
    assert "01 - One.flac" in r.output and "Not exported" not in r.output


def test_split_rejects_a_bad_date(env: Settings) -> None:
    src = media(env.input_dir)
    r = runner.invoke(app, ["split", str(src), "--date", "17/05/2024"])
    assert r.exit_code != 0


def _exported_album(env: Settings, tmp_path: Path) -> tuple[Path, Path]:
    """A real album exported from a real FLAC, like `cs split --auto` leaves it."""
    import livesplitter.export as ex
    from tests.export.test_export import CUTS, assets_for, plan_for, source

    src = source(env.input_dir, "show.flac", "-c:a", "flac")
    assets = assets_for(src, {"source": str(src), "title": "Show"})
    plan = plan_for(assets.duration_s, CUTS, ["One", "Two", "Three"])
    tracks = ex.export(plan, assets, env)
    return tracks[0].parent, src


def test_resplit_from_plan_json_after_editing_it(env: Settings, tmp_path: Path) -> None:
    album, src = _exported_album(env, tmp_path)
    plan = json.loads((album / "plan.json").read_text())
    plan["segments"][1]["title"] = "Renamed"
    (album / "plan.json").write_text(json.dumps(plan))
    r = runner.invoke(app, ["resplit", str(album), "--source", str(src)])
    assert r.exit_code == 0, r.output
    assert sorted(p.name for p in album.glob("*.flac"))[1] == "02 - Renamed.flac"
    assert len(list(album.parent.iterdir())) == 1  # replaced in place, no " (2)"


def test_resplit_from_the_cue_finds_the_source_in_done(env: Settings, tmp_path: Path) -> None:
    album, src = _exported_album(env, tmp_path)
    (album / "plan.json").unlink()
    done = env.input_dir / ".done"
    done.mkdir()
    src.rename(done / src.name)  # the watch folder moved it
    r = runner.invoke(app, ["resplit", str(album)])
    assert r.exit_code == 0, r.output
    assert [p.name for p in sorted(album.glob("*.flac"))] == [
        "01 - One.flac", "02 - Two.flac", "03 - Three.flac"
    ]  # fmt: skip


def test_resplit_without_a_source_says_so(env: Settings, tmp_path: Path) -> None:
    album, src = _exported_album(env, tmp_path)
    src.unlink()
    r = runner.invoke(app, ["resplit", str(album)])
    assert r.exit_code != 0 and "--source" in r.output


def test_plan_from_our_cue_sheet_round_trips() -> None:
    from tests.export.test_export import PRIORS, plan_for

    plan = plan_for(30.0, [7.32, 19.08], ["Opener", "Banter", "Closer"],
                    kinds=["song", "banter", "song"])  # fmt: skip
    album = layout.Album.from_priors(PRIORS)
    back = plan_from_cue(layout.cue_sheet(plan, album, "show.flac", "Live"), 30.0)
    assert [s.title for s in back.segments] == ["Opener", "Banter", "Closer"]
    assert [s.kind for s in back.segments] == ["song", "banter", "song"]
    starts = [s.start_s for s in back.segments]
    assert starts == pytest.approx([0.0, 7.32, 19.08], abs=1 / 75)
    assert back.segments[-1].end_s == 30.0
    assert back.priors == Priors(artist="The Band", date=dt.date(2024, 5, 17),
                                 venue="The Fillmore", city="San Francisco")  # fmt: skip


def test_a_deleted_track_comes_back_deleted_from_the_cue() -> None:
    from tests.export.test_export import PRIORS, plan_for

    plan = plan_for(30.0, [7.32, 19.08], ["Opener", "Talk", "Closer"])
    segs = [s.model_copy(update={"skip": s.index == 1}) for s in plan.segments]
    cue = layout.cue_sheet(plan.model_copy(update={"segments": segs}),
                           layout.Album.from_priors(PRIORS), "show.flac", "Live")  # fmt: skip
    back = plan_from_cue(cue, 30.0)
    got = [(s.title, s.skip, s.start_s, s.end_s) for s in back.segments]
    want = [("Opener", False), ("Banter", True), ("Closer", False)]
    assert [(t, k) for t, k, _, _ in got] == want
    starts = [a for _, _, a, _ in got]
    assert starts == pytest.approx([0.0, 7.32, 19.08], abs=1 / 75)
    assert [s.index for s in back.segments] == [0, 1, 2]


@pytest.mark.parametrize(
    ("rem", "title", "venue", "city"),
    [
        ('REM VENUE "Tiny Desk"\nREM CITY "Washington"', "Tiny Desk", "Tiny Desk", "Washington"),
        ('REM VENUE "Tiny Desk"', "Tiny Desk", "Tiny Desk", None),
        ('REM VENUE "KEXP"', "Live on KEXP", "KEXP", None),
        ('REM VENUE "Studio 4"', "Recorded at Studio 4", "Studio 4", None),  # the user's own
        ("", "2024-05-17 \u2013 The Fillmore, San Francisco", "The Fillmore", "San Francisco"),
        ("", "Some Video Title", None, None),  # the source title: not a place
    ],
)
def test_cue_gives_the_venue_also_from_older_exports(
    rem: str, title: str, venue: str | None, city: str | None
) -> None:
    cue = f'PERFORMER "The Band"\n{rem}\nTITLE "{title}"\nFILE "show.flac" WAVE\n'
    cue += '  TRACK 01 AUDIO\n    TITLE "Song"\n    INDEX 01 00:00:00\n'
    priors = plan_from_cue(cue, 30.0).priors
    assert (priors.venue, priors.city) == (venue, city)
    intros = {"Live on KEXP": "Live on", "Recorded at Studio 4": "Recorded at"}
    assert priors.venue_intro == intros.get(title)


def test_resplit_uses_the_decoded_length_the_plan_was_made_on(env: Settings) -> None:
    """Container durations can be minutes off (VBR MP3): the job store has the real one."""
    from livesplitter.models import AudioAssets, Job, SourceKind
    from livesplitter.service.cli import _find_source
    from livesplitter.service.store import JobRecord, JobStore

    src = media(env.input_dir)
    assets = AudioAssets(analysis_wav=src, source_audio=src, source_codec="flac",
                         duration_s=123.456)  # fmt: skip
    job = Job(source=str(src), kind=SourceKind.audio_file)
    JobStore.for_config(env.config_dir).add(JobRecord(job=job, assets=assets))
    assert _find_source(job.id, None, None, env).duration_s == 123.456
    assert _find_source(None, None, src, env).duration_s != 123.456  # --source: probed


def test_an_intro_and_outro_come_back_as_banter_from_the_cue() -> None:
    cue = (
        'PERFORMER "The Band"\nTITLE "Live on KEXP"\nFILE "show.webm" WAVE\n'
        '  TRACK 01 AUDIO\n    TITLE "Intro"\n    INDEX 01 00:00:00\n'
        '  TRACK 02 AUDIO\n    TITLE "Song"\n    INDEX 01 00:15:00\n'
        '  TRACK 03 AUDIO\n    TITLE "Outro"\n    INDEX 01 00:25:00\n'
    )
    back = plan_from_cue(cue, 30.0)
    got = [(s.kind, s.title) for s in back.segments]
    assert got == [("banter", "Intro"), ("song", "Song"), ("banter", "Outro")]


def test_a_deleted_ending_comes_back_deleted_from_the_cue() -> None:
    from tests.export.test_export import PRIORS, plan_for

    plan = plan_for(30.0, [7.32, 19.08], ["Opener", "Closer", "Outro"])
    segs = [s.model_copy(update={"skip": s.index == 2}) for s in plan.segments]
    cue = layout.cue_sheet(plan.model_copy(update={"segments": segs}),
                           layout.Album.from_priors(PRIORS), "show.flac", "Live")  # fmt: skip
    back = plan_from_cue(cue, 30.0)
    got = [(s.title, s.skip) for s in back.segments]
    assert got == [("Opener", False), ("Closer", False), ("Outro", True)]
    assert [s.end_s for s in back.segments] == pytest.approx([7.32, 19.08, 30.0], abs=1 / 75)


def test_resplit_of_a_copy_leaves_the_album_it_copies_alone(env: Settings,
                                                            tmp_path: Path) -> None:  # fmt: skip
    first, src = _exported_album(env, tmp_path)
    copy, _ = _exported_album(env, tmp_path)  # the same show again: " (2)"
    assert copy.name == f"{first.name} (2)"
    plan = json.loads((copy / "plan.json").read_text())
    plan["segments"][1]["title"] = "Renamed"
    (copy / "plan.json").write_text(json.dumps(plan))
    r = runner.invoke(app, ["resplit", str(copy), "--source", str(src)])
    assert r.exit_code == 0, r.output
    assert "02 - Renamed.flac" in {p.name for p in copy.glob("*.flac")}
    assert "02 - Two.flac" in {p.name for p in first.glob("*.flac")}  # untouched
    assert sorted(p.name for p in first.parent.iterdir()) == [first.name, copy.name]


def test_resplit_exports_in_the_format_chosen_in_the_ui(env: Settings, tmp_path: Path) -> None:
    from livesplitter.service import prefs

    album, src = _exported_album(env, tmp_path)
    prefs.save(env, prefs.Prefs(export_format="mp3"))
    r = runner.invoke(app, ["resplit", str(album), "--source", str(src)])
    assert r.exit_code == 0, r.output
    assert [p.suffix for p in sorted(album.glob("0*"))] == [".mp3"] * 3


def test_resplit_keeps_the_albums_own_cover_choice(env: Settings, tmp_path: Path) -> None:
    """The album's cover.jpg is the chosen art; without one, it had none (the job's
    thumbnail must not appear on a re-split)."""
    album, src = _exported_album(env, tmp_path)
    plan = json.loads((album / "plan.json").read_text())
    (album / "plan.json").write_text(json.dumps({**plan, "cover": "album"}))
    r = runner.invoke(app, ["resplit", str(album), "--source", str(src)])
    assert r.exit_code == 0, r.output
    assert json.loads((album / "plan.json").read_text())["cover"] == "none"
    assert not (album / "cover.jpg").exists()


def test_resplit_puts_an_album_in_a_live_folder_back_there(env: Settings, tmp_path: Path) -> None:
    import livesplitter.export as ex
    from tests.export.test_export import CUTS, assets_for, plan_for, source

    live = env.model_copy(update={"live_folder": True})
    src = source(env.input_dir, "show.flac", "-c:a", "flac")
    assets = assets_for(src, {"source": str(src), "title": "Show"})
    album = ex.export(plan_for(assets.duration_s, CUTS, ["One", "Two", "Three"]), assets, live)[
        0
    ].parent
    assert album.parent.name == "Live" and album.parent.parent.name == "The Band"
    r = runner.invoke(app, ["resplit", str(album), "--source", str(src)])  # live_folder off here
    assert r.exit_code == 0, r.output
    assert sorted(p.name for p in album.glob("*.flac"))[0] == "01 - One.flac"  # replaced in place
    assert sorted(p.name for p in album.parent.parent.iterdir()) == ["Live"]  # nothing beside it
