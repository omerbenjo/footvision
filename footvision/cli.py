"""`footvision` command-line interface."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from footvision.config import PipelineConfig, load_pipeline_config
from footvision.paths import outputs_dir

app = typer.Typer(help="FootVision: footvolley match analysis.", no_args_is_help=True)
weights_app = typer.Typer(help="Model weights.", no_args_is_help=True)
eval_app = typer.Typer(help="Evaluation harness (test set in eval/manifest.yaml).")
court_app = typer.Typer(help="Court calibration.", no_args_is_help=True)
app.add_typer(weights_app, name="weights")
app.add_typer(eval_app, name="eval")
app.add_typer(court_app, name="court")

VideoOpt = Annotated[
    Path, typer.Option("--video", "-v", exists=True, dir_okay=False, help="Input video.")
]
ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Pipeline config (default configs/pipeline.yaml).")
]
CourtOpt = Annotated[
    Path | None, typer.Option("--court-config", help="Venue config, e.g. configs/court/x.yaml.")
]


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _config(config: Path | None, court_config: Path | None) -> PipelineConfig:
    return load_pipeline_config(config, court_config)


def _points(text: str, n: int, what: str) -> list[tuple[float, float]]:
    try:
        pts = [tuple(float(v) for v in p.split(",")) for p in text.split(";") if p.strip()]
    except ValueError as exc:
        raise typer.BadParameter(f"{what}: expected 'x,y;x,y;...'") from exc
    if len(pts) != n or any(len(p) != 2 for p in pts):
        raise typer.BadParameter(f"{what}: expected {n} points 'x,y' separated by ';'")
    return [(p[0], p[1]) for p in pts]


# ----------------------------------------------------------------------------- run / render
@app.command()
def run(
    video: VideoOpt,
    config: ConfigOpt = None,
    court_config: CourtOpt = None,
    stage: Annotated[
        list[str] | None, typer.Option("--stage", help="Target stage(s); default: all implemented.")
    ] = None,
    from_stage: Annotated[
        str | None, typer.Option("--from", help="Re-run this stage and everything downstream.")
    ] = None,
    only: Annotated[
        str | None, typer.Option("--only", help="Run just this stage on cached inputs.")
    ] = None,
    force: Annotated[bool, typer.Option(help="Ignore the cache.")] = False,
    interactive: Annotated[
        bool, typer.Option(help="Open the court click tool if clicks are missing.")
    ] = sys.stdin.isatty(),
    device: Annotated[str, typer.Option(help="auto / cpu / mps / cuda")] = "auto",
    batch_size: Annotated[int, typer.Option(min=1)] = 8,
) -> None:
    """Run the pipeline DAG on a video."""
    from footvision.pipeline.dag import run_dag
    from footvision.pipeline.version import pipeline_version
    from footvision.stages import all_stages
    from footvision.video import video_ref

    cfg = _config(config, court_config)
    ref = video_ref(video)
    pv = pipeline_version(cfg)
    typer.echo(f"video_id={ref.video_id} pipeline_version={pv}")
    report = run_dag(
        all_stages(),
        ref,
        cfg,
        outputs_dir() / ref.video_id,
        pv,
        targets=stage,
        from_stage=from_stage,
        only=only,
        force=force,
        options={"interactive": interactive, "device": device, "batch_size": batch_size},
    )
    for r in report.results:
        status = "cached" if r.cached else f"{r.elapsed_s:8.2f}s"
        typer.echo(f"  {r.name:<9} {status:>9}  {r.artifact}")
    if report.skipped:
        typer.echo(f"  not implemented yet: {', '.join(report.skipped)}")


@app.command()
def render(
    video: VideoOpt,
    out: Annotated[Path | None, typer.Option(help="Output MP4.")] = None,
    trail: Annotated[int, typer.Option(min=1, help="Ball trail length (frames).")] = 20,
    start: Annotated[float, typer.Option(help="Start time (s).")] = 0.0,
    end: Annotated[float | None, typer.Option(help="End time (s).")] = None,
) -> None:
    """Write an overlay MP4 (ball trail + court lines) for visual inspection."""
    from footvision.render import render_overlay
    from footvision.video import video_ref

    ref = video_ref(video)
    run_dir = outputs_dir() / ref.video_id
    path = render_overlay(
        ref.path, run_dir, out or run_dir / "render" / "overlay.mp4", trail, start, end
    )
    typer.echo(str(path))


@app.command()
def version(config: ConfigOpt = None, court_config: CourtOpt = None) -> None:
    """Print package and pipeline versions."""
    from footvision import __version__
    from footvision.pipeline.version import pipeline_version

    typer.echo(
        f"footvision {__version__}  "
        f"pipeline_version {pipeline_version(_config(config, court_config))}"
    )


@app.command()
def serve(
    host: str = "127.0.0.1", port: Annotated[int, typer.Option(envvar="API_PORT")] = 8010
) -> None:
    """Run the API (needs the `api` extra)."""
    import uvicorn

    uvicorn.run("footvision.api.app:app", host=host, port=port)


# ----------------------------------------------------------------------------- weights
@weights_app.command("pull")
def weights_pull(
    players: Annotated[
        bool, typer.Option("--players/--no-players", help="RF-DETR (players.model_size).")
    ] = True,
    pose: Annotated[bool, typer.Option("--pose/--no-pose", help="RTMPose (pose.model).")] = True,
    config: ConfigOpt = None,
) -> None:
    """Download weights into weights/ and write weights/manifest.json."""
    from footvision.weights import RFDETR_SOURCES, RTMPOSE_SOURCES, pull, pull_urls, read_manifest

    cfg = _config(config, None)
    path = pull()
    extra = []
    if players:
        extra.append(RFDETR_SOURCES[cfg.players.model_size])
    if pose:
        extra.append(RTMPOSE_SOURCES[cfg.pose.model])
    if extra:
        path = pull_urls(extra)
    for e in read_manifest(path.parent).values():
        typer.echo(
            f"{e.file}  {e.size_bytes / 1e6:.1f} MB  sha256={e.sha256}  "
            f"({e.source}@{e.revision[:7]})"
        )
    typer.echo(f"manifest: {path}")


@weights_app.command("verify")
def weights_verify() -> None:
    """Check every manifest entry's sha256."""
    from footvision.paths import weights_dir
    from footvision.weights import WeightsError, read_manifest, verified_path

    entries = read_manifest()
    if not entries:
        typer.echo("no weights/manifest.json; run `footvision weights pull`", err=True)
        raise typer.Exit(1)
    failed = False
    for name in entries:
        try:
            verified_path(weights_dir() / name)
            typer.echo(f"ok    {name}")
        except WeightsError as exc:
            failed = True
            typer.echo(f"FAIL  {exc}", err=True)
    raise typer.Exit(1 if failed else 0)


# ----------------------------------------------------------------------------- court
@court_app.command("calibrate")
def court_calibrate(
    video: VideoOpt,
    config: ConfigOpt = None,
    court_config: CourtOpt = None,
    frame: Annotated[int, typer.Option(min=0, help="Frame to click on.")] = 0,
    size: Annotated[float | None, typer.Option(help="Court half size in m (8/8.5/9).")] = None,
    corners: Annotated[
        str | None,
        typer.Option(
            help="Non-interactive: 'x,y;x,y;x,y;x,y' near-left, near-right, far-right, far-left."
        ),
    ] = None,
    net: Annotated[
        str | None, typer.Option(help="Non-interactive: net top ends 'x,y;x,y' (left, right).")
    ] = None,
) -> None:
    """Record court clicks for a video (OpenCV tool, or explicit --corners/--net)."""
    from footvision.court import CourtClicks, calibrate
    from footvision.stages.court import save_clicks
    from footvision.video import read_frame, video_ref

    cfg = _config(config, court_config)
    ref = video_ref(video)
    size_m = size if size is not None else cfg.court.size_m
    if corners is not None or net is not None:
        if corners is None or net is None:
            raise typer.BadParameter("give both --corners and --net")
        h, w = read_frame(ref.path, frame).shape[:2]
        clicks: CourtClicks | None = CourtClicks(
            frame_index=frame,
            image_size=(w, h),
            size_m=size_m,
            corners_px=_points(corners, 4, "--corners"),
            net_top_px=_points(net, 2, "--net"),
        )
    else:
        from footvision.court_tool import collect_clicks

        clicks = collect_clicks(ref.path, size_m, cfg.court.net_height_m, frame_index=frame)
    if clicks is None:
        typer.echo("aborted", err=True)
        raise typer.Exit(1)
    path = save_clicks(outputs_dir() / ref.video_id, clicks)
    check = calibrate(clicks, cfg.court.net_height_m).net_check
    verdict = "OK" if check.ok else "FAILED: re-click"
    typer.echo(f"saved {path}")
    typer.echo(
        f"net check ({check.method}): errors {[round(e * 100, 1) for e in check.errors_m]} cm, "
        f"limit {check.threshold_m * 100:.0f} cm -> {verdict}"
    )


# ----------------------------------------------------------------------------- eval
@eval_app.command("ball")
def eval_ball_cmd(
    manifest: Annotated[Path, typer.Option(help="Test-set manifest.")] = Path("eval/manifest.yaml"),
    results_dir: Annotated[Path, typer.Option(help="Where results JSON goes.")] = Path(
        "eval/results"
    ),
    config: ConfigOpt = None,
) -> None:
    """Ball P/R/F1 (10 px @1080p) against TrackNet CSV annotations."""
    from footvision.evaluation.harness import eval_ball
    from footvision.pipeline.version import pipeline_version

    pv = pipeline_version(_config(config, None))
    result = eval_ball(manifest, pv, results_dir)
    header = (
        f"{'video':<24}{'P':>8}{'R':>8}{'F1':>8}{'acc':>8}"
        f"{'TP':>7}{'FP1':>6}{'FP2':>6}{'FN':>6}{'TN':>7}"
    )
    typer.echo(f"pipeline_version {pv}\n{header}\n{'-' * len(header)}")
    rows = [*result["videos"].items(), ("OVERALL", result["overall"])]
    for vid, m in rows:
        c = m["counts"]
        typer.echo(
            f"{vid:<24}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{m['accuracy']:>8.3f}"
            f"{c['tp']:>7}{c['fp1']:>6}{c['fp2']:>6}{c['fn']:>6}{c['tn']:>7}"
        )
    typer.echo(f"results: {result['results_path']}")


ManifestOpt = Annotated[Path, typer.Option(help="Test-set manifest.")]
ResultsOpt = Annotated[Path, typer.Option(help="Where results JSON goes.")]


def _print_eval(result: dict[str, Any]) -> None:
    """Per-video and overall metrics with their MVP targets, as JSON."""
    keys = ("pipeline_version", "metric", "target", "targets", "videos", "overall")
    typer.echo(json.dumps({k: result[k] for k in keys if k in result}, indent=2))
    typer.echo(f"results: {result['results_path']}")


@eval_app.command("rally")
def eval_rally_cmd(
    manifest: ManifestOpt = Path("eval/manifest.yaml"),
    results_dir: ResultsOpt = Path("eval/results"),
    config: ConfigOpt = None,
) -> None:
    """Rally segmentation: mean IoU of annotated rallies vs predictions (target >= 0.85)."""
    from footvision.evaluation.harness import eval_rally
    from footvision.pipeline.version import pipeline_version

    _print_eval(eval_rally(manifest, pipeline_version(_config(config, None)), results_dir))


@eval_app.command("touches")
def eval_touches_cmd(
    manifest: ManifestOpt = Path("eval/manifest.yaml"),
    results_dir: ResultsOpt = Path("eval/results"),
    config: ConfigOpt = None,
) -> None:
    """Touch F1 (+-3 frames), attribution and body-part accuracy."""
    from footvision.evaluation.harness import eval_touches
    from footvision.pipeline.version import pipeline_version

    _print_eval(eval_touches(manifest, pipeline_version(_config(config, None)), results_dir))


@eval_app.command("players")
def eval_players_cmd(
    manifest: ManifestOpt = Path("eval/manifest.yaml"),
    results_dir: ResultsOpt = Path("eval/results"),
    config: ConfigOpt = None,
) -> None:
    """ID switches per rally and court-mapping error on known check points."""
    from footvision.evaluation.harness import eval_players
    from footvision.pipeline.version import pipeline_version

    _print_eval(eval_players(manifest, pipeline_version(_config(config, None)), results_dir))


if __name__ == "__main__":
    app()
