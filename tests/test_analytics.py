"""Phase 4: stats, insight rules, wording (no network), naming, clips and the report."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from footvision.analytics import wording
from footvision.analytics.clips import blur_boxes, boxes_at, cut_clip
from footvision.analytics.insights import InsightContext, evaluate_all, select
from footvision.analytics.insights.base import InsightResult
from footvision.analytics.insights.coverage_gap import between
from footvision.analytics.report import build_report, render_html
from footvision.analytics.stats import StatsParams, compute_stats, distance
from footvision.config import PipelineConfig
from footvision.naming import Assignment, SlotName, remap_events, remap_players
from footvision.schemas import BodyPart, MatchEvents, Rally, Touch, TouchType

S = 8.5
FPS = 25.0
SPAN = 80  # frames per rally; rally i covers [100 i, 100 i + SPAN]
HOME = {"A1": (3.0, 4.0), "A2": (6.0, 4.0), "B1": (3.0, 13.0), "B2": (6.0, 13.0)}


def _rally(i: int, server: str, serve_land: tuple[float, float], land: tuple[float, float],
           winner: str, uncertain: bool = False) -> Rally:  # fmt: skip
    f0 = 100 * i
    return Rally(
        rally_id=i,
        start_frame=f0,
        end_frame=f0 + SPAN,
        serving_team=server[0],
        winner_team=winner,
        end_reason="ball_in",
        landing_xy=land,
        uncertain=uncertain,
        touches=[
            Touch(
                frame=f0 + 5,
                player=server,
                type=TouchType.SERVE,
                body_part=BodyPart.FOOT,
                ball_landing_xy=serve_land,
            ),
            Touch(frame=f0 + 30, player="B1", type=TouchType.RECEPTION, body_part=BodyPart.CHEST),
        ],
    )


def _match() -> MatchEvents:
    deep, middle = (4.5, 2 * S - 1.0), (4.5, 12.75)
    rallies = [_rally(i, "A1", deep, (4.5, 13.0), "A") for i in range(3)]  # lands between B
    rallies += [_rally(i, "A1", middle, (4.5, 4.0), "B") for i in range(3, 6)]  # between A
    rallies.append(_rally(6, "A2", middle, (0.1, 4.0), "B", uncertain=True))
    return MatchEvents(video_id="v", pipeline_version="t", fps=FPS, rallies=rallies,
                       court_size_m=S)  # fmt: skip


def _players(n: int = 700) -> pd.DataFrame:
    rows = []
    for f in range(n):
        for slot, (x, y) in HOME.items():
            if slot == "A1":
                x += 0.5 * np.sin(f / 10)
            rows.append({"frame": f, "player_id": slot, "team": slot[0], "cx": x, "cy": y})
    return pd.DataFrame(rows)


def _params(config: PipelineConfig) -> StatsParams:
    return StatsParams(size_m=S, fps=FPS, cell_m=config.stats.heatmap_cell_m, max_step_frames=5)


def _ctx(config: PipelineConfig) -> tuple[InsightContext, dict[str, Any]]:
    events, players = _match(), _players()
    stats = compute_stats(events, players, _params(config), Assignment().names())
    return InsightContext(events, stats, players, S, FPS, config.insights), stats


def test_distance_skips_gaps() -> None:
    df = pd.DataFrame({"frame": [0, 1, 2, 50], "cx": [0.0, 1.0, 2.0, 100.0], "cy": [0.0] * 4})
    assert distance(df, max_step=5) == pytest.approx(2.0)


def test_stats(config: PipelineConfig) -> None:
    _, stats = _ctx(config)
    a1 = stats["players"]["A1"]
    assert a1["serves"]["n"] == 6 and a1["serves"]["win_pct"] == 50.0
    assert len(a1["serves"]["landing"]) == 6
    assert a1["distance_in_play_m"] < a1["distance_m"]
    assert stats["players"]["A2"]["serves"]["decided"] == 0  # its only rally is uncertain
    assert stats["excluded_uncertain"] == 1 and stats["decided_rallies"] == 6
    assert stats["teams"]["A"]["on_serve"] == {"n": 6, "won": 3, "win_pct": 50.0}
    assert stats["teams"]["B"]["on_reception"]["win_pct"] == 50.0
    # heatmap: in-play seconds of each player = 7 rallies x (SPAN + 1) frames
    secs = np.asarray(stats["players"]["B2"]["heatmap"]["seconds"]).sum()
    assert secs == pytest.approx(7 * (SPAN + 1) / FPS, abs=0.1)
    assert stats["players"]["B1"]["touches_by_body_part"] == {"chest": 7}


def test_between() -> None:
    assert between((4.5, 13.0), (3.0, 13.0), (6.0, 13.0), 1.0)
    assert not between((3.2, 13.0), (3.0, 13.0), (6.0, 13.0), 1.0)  # on a player
    assert not between((4.5, 13.0), (3.0, 13.0), (3.0, 13.0), 1.0)  # partners together


def test_rules_find_coverage_gap_and_serve_efficiency(config: PipelineConfig) -> None:
    ctx, _ = _ctx(config)
    found = {(r.rule_id, r.subject): r for r in evaluate_all(ctx)}
    gap_b = found[("coverage_gap", "B")]
    assert gap_b.facts == {"lost": 3, "between": 3, "share_pct": 100}
    assert gap_b.rallies == [0, 1, 2]
    assert ("coverage_gap", "A") in found
    serve = found[("serve_efficiency", "A1")]
    assert serve.facts["better"] == "deep" and serve.facts["deep_win_pct"] == 100
    assert serve.facts["middle_win_pct"] == 0


def test_select_keeps_strongest_once() -> None:
    rs = [InsightResult("x", "A", {}, s) for s in (0.2, 0.9)] + [InsightResult("y", "B", {}, 0.5)]
    out = select(rs, 5)
    assert [(r.rule_id, r.score) for r in out] == [("x", 0.9), ("y", 0.5)]
    assert len(select(rs, 1)) == 1


def test_numbers_check() -> None:
    facts = {"lost": 4, "share_pct": 75, "rate": 0.5}
    assert wording.numbers_ok("B1: 3 of 4 lost? no", facts) is False
    assert wording.numbers_ok("A1 lost 4 points, 75% of them, rate 0.5", facts)
    assert wording.numbers_ok("A1 lost 4 points, 75% of them, rate 0,5", facts)


def test_template_wording_without_llm(config: PipelineConfig) -> None:
    ctx, _ = _ctx(config)
    results = select(evaluate_all(ctx), 5)
    cfg = config.insights.model_copy(update={"use_llm": False, "language": "en"})
    names = {"A1": "Dana", "A2": "Noa", "B1": "Yoni", "B2": "Gal"}
    worded, meta = wording.word_insights(results, cfg, names)
    assert meta["llm_used"] == 0 and all(w.source == "template" for w in worded)
    gap = next(w for w in worded if w.rule_id == "coverage_gap" and w.subject == "B")
    assert gap.text.startswith("Yoni & Gal: 3 of the 3 points")


def test_llm_wording_is_checked_and_named(
    config: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("anthropic")
    r = InsightResult("serve_efficiency", "A1", {"deep_win_pct": 100, "deep_n": 3}, 0.9,
                      template={"en": "{who}: {deep_win_pct}% ({deep_n})"})  # fmt: skip
    r2 = InsightResult("coverage_gap", "B", {"lost": 3}, 0.8, template={"en": "{who}: {lost}"})
    sent: list[list[InsightResult]] = []

    def fake(results: list[InsightResult], cfg: Any) -> dict[str, dict[str, str]]:
        sent.append(results)
        return {
            "i0": {"title": "A1 serves", "text": "A1 wins 100% of deep serves (3)."},
            "i1": {"title": "Gap", "text": "B1 and B2 lost 7 points."},  # 7 is invented
        }

    monkeypatch.setattr(wording, "_call_llm", fake)
    cfg = config.insights.model_copy(update={"use_llm": True, "language": "en"})
    worded, meta = wording.word_insights([r, r2], cfg, {"A1": "Dana", "B1": "Yoni", "B2": "Gal"})
    assert worded[0].source == "llm" and worded[0].text == "Dana wins 100% of deep serves (3)."
    assert worded[0].title == "Dana serves"
    assert worded[1].source == "template" and worded[1].text == "Yoni & Gal: 3"
    assert meta["llm_used"] == 1


def test_llm_payload_has_no_names(config: PipelineConfig) -> None:
    r = InsightResult("coverage_gap", "B", {"lost": 3}, 0.8, template={"he": "{who}: {lost}"})
    # the draft sent to the model uses slot labels, never the names
    assert r.text("he", wording._labels()) == "B1 & B2: 3"


def test_naming_swaps_teams() -> None:
    a = Assignment(
        slots={
            "A1": SlotName(name="Yoni", slot="B1"),
            "A2": SlotName(name="Gal", slot="B2"),
            "B1": SlotName(name="Dana", slot="A1"),
            "B2": SlotName(name="Noa", slot="A2"),
        }
    )
    ev = remap_events(_match(), a)
    assert ev.rallies[0].serving_team == "B" and ev.rallies[0].winner_team == "B"
    assert ev.rallies[0].touches[0].player == "B1"
    df = remap_players(_players(3), a)
    assert set(df[df["team"] == "A"]["player_id"]) == {"A1", "A2"}
    assert a.names()["A1"] == "Dana"
    with pytest.raises(ValueError):
        Assignment(slots={"A1": SlotName(name="x", slot="B1"), "A2": SlotName(name="y", slot="B1")})


def test_blur_hides_bystanders() -> None:
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    others = pd.DataFrame({"frame": [10], "x1": [20.0], "y1": [20.0], "x2": [60.0], "y2": [90.0]})
    assert len(boxes_at(others, 12)) == 1 and len(boxes_at(others, 40)) == 0
    out = blur_boxes(frame.copy(), boxes_at(others, 10))
    assert out[30:80, 25:55].std() < frame[30:80, 25:55].std() / 3
    assert np.array_equal(out[:, 100:], frame[:, 100:])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_cut_clip(tmp_path: Path) -> None:
    src = tmp_path / "in.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (160, 120))
    for i in range(30):
        vw.write(np.full((120, 160, 3), i * 8, np.uint8))
    vw.release()
    others = pd.DataFrame(columns=["frame", "x1", "y1", "x2", "y2", "conf"])
    out = cut_clip(src, 5, 14, FPS, others, tmp_path / "clips" / "c.mp4")
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    cap.release()


def test_report(config: PipelineConfig) -> None:
    _, stats = _ctx(config)
    stats["names"] = {"A1": "Dana <b>", "A2": "Noa", "B1": "Yoni", "B2": "Gal"}
    insights = [
        {
            "id": "i0",
            "title": "Gap",
            "text": "Yoni & Gal: 3 of 3",
            "rule_id": "coverage_gap",
            "subject": "B",
            "clips": [{"rally_id": 0, "path": "clips/i0_r0.mp4"}],
        },
    ]
    report = build_report(stats, insights, {"llm_used": 0})
    assert report["summary"]["points"] == {"A": 3, "B": 4}
    assert report["players"]["A1"]["serve_win_pct"] == 50.0
    for lang in ("he", "en"):
        html = render_html(report, stats, lang)
        assert "Dana &lt;b&gt;" in html and "Dana <b>" not in html  # names are escaped
        assert "clips/i0_r0.mp4" in html and "<svg" in html
    assert 'dir="rtl"' in render_html(report, stats, "he")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_stats_and_insights_stages(config: PipelineConfig, tmp_path: Path) -> None:
    from footvision.naming import save_assignment
    from footvision.pipeline.dag import StageContext
    from footvision.stages.base import read_json, write_json
    from footvision.stages.insights import InsightsStage
    from footvision.stages.players import write_players_parquet
    from footvision.stages.stats import StatsStage
    from footvision.video import VideoRef

    n = 700
    video = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (64, 48))
    for _ in range(n):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    probe = {
        "path": str(video), "width": 64, "height": 48, "rotation": 0, "fps": FPS,
        "avg_frame_rate": "25/1", "r_frame_rate": "25/1", "n_frames": n, "duration_s": n / FPS,
        "codec": "mpeg4", "pix_fmt": "yuv420p", "low_reliability": False, "reasons": [],
    }  # fmt: skip
    run = tmp_path / "run"
    write_json(run / "probe" / "probe.json", probe)
    write_json(run / "touches" / "match_events.json", _match().model_dump(mode="json"))
    df = _players(n).rename(columns={"cx": "sx", "cy": "sy"})
    df = df.assign(x1=0.0, y1=0.0, x2=10.0, y2=20.0, speed=0.0, track_id=1, conf=0.9,
                   interpolated=False, reid_uncertain=False)  # fmt: skip
    write_players_parquet(df, run / "players" / "players.parquet")
    save_assignment(run, Assignment(slots={"B1": SlotName(name="Yoni", slot="B1")}))
    cfg = config.model_copy(
        update={"insights": config.insights.model_copy(update={"use_llm": False})}
    )
    ref = VideoRef(video, "v", "x")

    def ctx(stage: str, inputs: dict[str, Path]) -> StageContext:
        return StageContext(ref, cfg, run, run / stage, inputs, "t")

    stats_path = StatsStage().run(
        ctx("stats", {
            "probe": run / "probe" / "probe.json",
            "touches": run / "touches" / "match_events.json",
            "players": run / "players" / "players.parquet",
        })
    )  # fmt: skip
    assert read_json(stats_path)["names"]["B1"] == "Yoni"
    report_path = InsightsStage().run(
        ctx("insights", {
            "probe": run / "probe" / "probe.json",
            "stats": stats_path,
            "players": run / "players" / "players.parquet",
        })
    )  # fmt: skip
    report = read_json(report_path)
    assert 3 <= len(report["insights"]) <= 5
    gap = next(i for i in report["insights"] if i["rule_id"] == "coverage_gap"
               and i["subject"] == "B")  # fmt: skip
    assert gap["text"].startswith("Yoni & B2")
    assert gap["clips"] and (run / "insights" / gap["clips"][0]["path"]).is_file()
    assert (run / "insights" / "report.html").read_text(encoding="utf-8").count("<video") >= 1
