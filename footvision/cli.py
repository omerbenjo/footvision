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
train_app = typer.Typer(help="Phase 1 data and training tools.", no_args_is_help=True)
api_app = typer.Typer(help="Backend administration (needs the `api` extra).", no_args_is_help=True)
broadcast_app = typer.Typer(
    help="TV broadcasts: scoreboard, replays, points.", no_args_is_help=True
)
app.add_typer(weights_app, name="weights")
app.add_typer(eval_app, name="eval")
app.add_typer(court_app, name="court")
app.add_typer(train_app, name="train")
app.add_typer(api_app, name="api")
app.add_typer(broadcast_app, name="broadcast")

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


@app.command()
def worker(
    burst: Annotated[bool, typer.Option(help="Exit when the queue is empty.")] = False,
) -> None:
    """Run an RQ worker for preview / process / refresh jobs (GPU machine)."""
    from redis import Redis
    from rq import Queue, Worker

    from footvision.api.settings import get_settings

    s = get_settings()
    conn = Redis.from_url(s.redis_url)
    Worker([Queue(s.queue_name, connection=conn)], connection=conn).work(burst=burst)


@api_app.command("create-user")
def api_create_user(
    email: Annotated[str, typer.Option()],
    role: Annotated[str, typer.Option(help="player / coach / admin")] = "player",
    name: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Create a user and print its API token (shown once)."""
    from footvision.api.auth import create_user
    from footvision.api.db import ROLES
    from footvision.api.session import session_factory

    if role not in ROLES:
        raise typer.BadParameter(f"role must be one of {ROLES}")
    with session_factory()() as session:
        user, token = create_user(session, email, role, name)
        session.commit()
        typer.echo(f"user {user.id} ({role})\ntoken: {token}")


@api_app.command("purge-videos")
def api_purge_videos() -> None:
    """Delete source videos past their retention period (run daily, e.g. from cron)."""
    from footvision.api.deps import get_storage
    from footvision.api.retention import purge_expired_videos
    from footvision.api.session import session_factory

    with session_factory()() as session:
        purged = purge_expired_videos(session, get_storage())
    typer.echo(f"deleted {len(purged)} source videos")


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


@eval_app.command("coco-ball")
def eval_coco_ball_cmd(
    dir: Annotated[
        Path, typer.Option("--dir", exists=True, file_okay=False, help="Roboflow COCO export.")
    ],
    splits: Annotated[str, typer.Option(help="Comma-separated splits; empty = all.")] = "",
    model_size: Annotated[str, typer.Option(help="RF-DETR COCO checkpoint size.")] = "medium",
    device: Annotated[str, typer.Option(help="auto / cpu / mps / cuda")] = "auto",
    batch: Annotated[int, typer.Option(min=1)] = 8,
    aspect: Annotated[float, typer.Option(help="Original frame aspect (un-stretch).")] = 16 / 9,
    weights: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Fine-tuned checkpoint; default: COCO."),
    ] = None,
    class_name: Annotated[str | None, typer.Option(help="Class; default: sports ball.")] = None,
    out: Annotated[Path | None, typer.Option(help="Results JSON.")] = None,
    config: ConfigOpt = None,
) -> None:
    """Ball F1 per frame on a COCO export's originals: COCO `sports ball` or `--weights`."""
    from footvision.evaluation.coco_ball import detect_frames, summarise
    from footvision.paths import weights_dir
    from footvision.players.detect import RFDETRDetector
    from footvision.stages.ball import pick_device
    from footvision.training.coco_inspect import group_copies, load_export, thumbnail
    from footvision.weights import RFDETR_SOURCES, verified_path

    cfg = _config(config, None).training
    images = load_export(dir)
    groups = group_copies(images, [thumbnail(im.path, cfg.coco_thumb_px) for im in images], cfg)
    wanted = {s for s in splits.split(",") if s}
    originals = [images[g[0]] for g in groups if not wanted or images[g[0]].split in wanted]
    name = class_name or ("ball" if weights else "sports ball")
    ckpt = weights or verified_path(weights_dir() / RFDETR_SOURCES[model_size].filename)
    detector = RFDETRDetector(
        model_size,
        ckpt,
        str(pick_device(device)),
        threshold=0.01,
        class_name=name,
        fine_tuned=weights is not None,
    )
    results = detect_frames(originals, detector, aspect, batch)
    model = f"rf-detr-{model_size} ({weights.name if weights else 'COCO'} {name})"
    summary = {"dataset": str(dir), "model": model, "originals": len(originals),
               **summarise(results)}  # fmt: skip
    text = json.dumps(summary, indent=2)
    tag = f"rfdetr-{model_size}" + (f"_{weights.stem}" if weights else "")
    path = out or Path("eval/results") / f"coco_ball_{dir.name}_{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@eval_app.command("coco-players")
def eval_coco_players_cmd(
    dir: Annotated[
        Path, typer.Option("--dir", exists=True, file_okay=False, help="Roboflow COCO export.")
    ],
    splits: Annotated[str, typer.Option(help="Comma-separated splits; empty = all.")] = "test",
    device: Annotated[str, typer.Option(help="auto / cpu / mps / cuda")] = "auto",
    batch: Annotated[int, typer.Option(min=1)] = 8,
    aspect: Annotated[float, typer.Option(help="Original frame aspect (un-stretch).")] = 16 / 9,
    weights: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Fine-tuned checkpoint; default: COCO."),
    ] = None,
    class_name: Annotated[str | None, typer.Option(help="Class to keep; default: person.")] = None,
    out: Annotated[Path | None, typer.Option(help="Results JSON.")] = None,
    config: ConfigOpt = None,
) -> None:
    """Player recall per labelled class: COCO person, or a fine-tuned `--weights` checkpoint."""
    from footvision.evaluation.coco_players import detect_players, summarise
    from footvision.paths import weights_dir
    from footvision.players.detect import RFDETRDetector
    from footvision.stages.ball import pick_device
    from footvision.training.coco_inspect import group_copies, load_export, thumbnail
    from footvision.weights import RFDETR_SOURCES, verified_path

    cfg = _config(config, None)
    images = load_export(dir)
    thumbs = [thumbnail(im.path, cfg.training.coco_thumb_px) for im in images]
    groups = group_copies(images, thumbs, cfg.training)
    wanted = {s for s in splits.split(",") if s}
    originals = [images[g[0]] for g in groups if not wanted or images[g[0]].split in wanted]
    size = cfg.players.model_size
    name = class_name or ("player" if weights else "person")
    ckpt = weights or verified_path(weights_dir() / RFDETR_SOURCES[size].filename)
    detector = RFDETRDetector(
        size, ckpt, str(pick_device(device)), 0.1, class_name=name, fine_tuned=weights is not None
    )
    frames = detect_players(originals, detector, aspect, batch)
    tag = f"rfdetr-{size}" + (f"_{weights.stem}" if weights else "")
    summary = {
        "dataset": str(dir),
        "model": f"rf-detr-{size} ({weights.name if weights else 'COCO'} {name})",
        "operating_threshold": cfg.players.det_conf,
        "originals": len(originals),
        **summarise(frames),
    }
    text = json.dumps(summary, indent=2)
    path = out or Path("eval/results") / f"coco_players_{dir.name}_{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


# ----------------------------------------------------------------------------- broadcast
@broadcast_app.command("points")
def broadcast_points(
    video: VideoOpt,
    broadcast: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="configs/broadcast/<name>.yaml")
    ],
    teams: Annotated[
        str, typer.Option(help="Team names, top row then bottom row, separated by '|'.")
    ] = "",
    template: Annotated[
        Path | None, typer.Option(help="Also write an annotation CSV here.")
    ] = None,
    reuse: Annotated[
        bool, typer.Option(help="Reuse the saved per-frame readings (after tuning thresholds).")
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Split a broadcast into points from the scoreboard; replays are skipped (ADR-0032)."""
    from footvision.broadcast.points import Point, write_template
    from footvision.broadcast.run import analyse_timeline, load_crops, run_timeline, save_crops
    from footvision.config import load_broadcast_file
    from footvision.video import video_ref

    cfg = _config(config, None).broadcast
    layout = load_broadcast_file(broadcast)
    out = outputs_dir() / video_ref(video).video_id / "broadcast" / "points.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    saved, crops_file = out.with_name("timeline.json"), out.with_name("crops.npz")
    if reuse and saved.is_file():
        timeline = json.loads(saved.read_text(encoding="utf-8"))
        crops = load_crops(crops_file) if crops_file.is_file() else None
    else:
        timeline = run_timeline(video, layout, cfg)
        crops = timeline.pop("crops")
        saved.write_text(json.dumps(timeline), encoding="utf-8")
        save_crops(crops_file, crops)
    report = analyse_timeline(timeline, cfg, crops)
    names = tuple(teams.split("|")) if "|" in teams else ("top row", "bottom row")
    head = {"broadcast": layout.name, "video": str(video.resolve()), "teams": list(names[:2])}
    out.write_text(json.dumps({**head, **report}, indent=2), encoding="utf-8")
    if template is not None:
        points = [Point.from_report(p) for p in report["points"]]
        write_template(points, (names[0], names[1]), template)
    typer.echo(
        f"digits read by {report['digit_reader']}; "
        f"{len(report['points'])} points, {report['flagged']} flagged, "
        f"{len(report['ignored_states'])} scoreboard states ignored -> {out}"
    )


@broadcast_app.command("shots")
def broadcast_shots(
    video: VideoOpt,
    labels: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Labelled seconds (M/O) to fit on."),
    ] = None,
    classifier: Annotated[
        Path | None,
        typer.Option(help="Classifier .npz: loaded without --labels, else written here too."),
    ] = None,
    device: Annotated[str, typer.Option(help="auto / cpu / mps / cuda")] = "auto",
    config: ConfigOpt = None,
) -> None:
    """Rally windows from main-camera shots (ADR-0036); run after `broadcast points`."""
    import numpy as np

    from footvision.broadcast.frames import sample_frames
    from footvision.broadcast.shots import (
        ShotClassifier,
        apply_shots,
        blocked_cv_errors,
        frame_features,
        load_labels,
    )
    from footvision.stages.ball import pick_device
    from footvision.video import video_ref

    cfg = _config(config, None).broadcast
    base = outputs_dir() / video_ref(video).video_id / "broadcast"
    points_file = base / "points.json"
    if not points_file.is_file():
        raise typer.BadParameter(f"run `broadcast points` first: {points_file} is missing")
    work = base / "shots"
    work.mkdir(parents=True, exist_ok=True)
    frames_file, feats_file = work / "frames.npy", work / "features.npy"
    if not feats_file.is_file():
        if not frames_file.is_file():
            web = base / "video_web.mp4"
            source = web if web.is_file() else video
            frames = [f for _, f in sample_frames(source, cfg.shot_fps, cfg.shot_size)]
            np.save(frames_file, np.stack(frames))
        np.save(feats_file, frame_features(np.load(frames_file), str(pick_device(device))))
    feats = np.load(feats_file)
    if labels is not None:
        labelled = {t: v for t, v in load_labels(labels).items() if t < len(feats)}
        wrong = blocked_cv_errors(feats, labelled, cfg.shot_cv_folds, cfg.shot_l2, cfg.shot_iters)
        ts = sorted(labelled)
        clf = ShotClassifier.fit(feats[ts], [labelled[t] for t in ts], cfg.shot_l2, cfg.shot_iters)
        clf.save(work / "classifier.npz")
        if classifier is not None:
            clf.save(classifier)
        typer.echo(f"{len(ts)} labelled seconds; blocked CV errors {len(wrong)}: {wrong}")
    elif classifier is not None:
        clf = ShotClassifier.load(classifier)
    else:
        raise typer.BadParameter("give --labels or --classifier")
    p_main = clf.prob(feats)
    np.save(work / "p_main.npy", p_main)
    report = apply_shots(json.loads(points_file.read_text(encoding="utf-8")), list(p_main), cfg)
    points_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    none = sum(1 for p in report["points"] if not p["live"])
    typer.echo(
        f"{float((p_main > cfg.shot_threshold).mean()):.0%} of seconds main camera; "
        f"{len(report['points'])} points, {none} without main-camera footage, "
        f"{report['flagged']} flagged -> {points_file}"
    )


@broadcast_app.command("detect")
def broadcast_detect(
    video: VideoOpt,
    broadcast: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="configs/broadcast/<name>.yaml")
    ],
    only: Annotated[str, typer.Option(help="Points to run, e.g. '1-3,2-10'; empty = all.")] = "",
    device: Annotated[str, typer.Option(help="auto / cpu / mps / cuda")] = "auto",
    config: ConfigOpt = None,
) -> None:
    """Players and ball on each point's live footage (ADR-0037); run after `broadcast shots`.
    Points already done are skipped, so the run can stop and resume."""
    import time

    from footvision.broadcast.detect import detect_frames, point_file
    from footvision.broadcast.frames import sample_frames
    from footvision.config import load_broadcast_file
    from footvision.paths import weights_dir
    from footvision.players.detect import RFDETRDetector
    from footvision.stages.ball import pick_device
    from footvision.stages.players import detector_weights
    from footvision.video import video_ref
    from footvision.weights import pinned_path

    pipeline = _config(config, None)
    cfg = pipeline.broadcast
    layout = load_broadcast_file(broadcast)
    base = outputs_dir() / video_ref(video).video_id / "broadcast"
    report = json.loads((base / "points.json").read_text(encoding="utf-8"))
    if not any("live" in p for p in report["points"]):
        raise typer.BadParameter("run `broadcast shots` first: points.json has no live stretches")
    wanted = {s.strip() for s in only.split(",") if s.strip()}
    dev = str(pick_device(device))
    pcfg = pipeline.players
    fine_tuned = pcfg.weights_file is not None
    players = RFDETRDetector(
        pcfg.model_size,
        detector_weights(pcfg),
        dev,
        cfg.detect_player_conf,
        pcfg.class_name,
        fine_tuned,
    )
    ball_path = pinned_path(weights_dir() / cfg.ball_weights_file, cfg.ball_weights_sha256)
    ball = RFDETRDetector("medium", ball_path, dev, cfg.detect_ball_conf, "ball", True)
    out_dir = base / "detections"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = layout.frame_size
    for p in report["points"]:
        key = f"{p['set_no']}-{p['number']}"
        path = point_file(out_dir, p)
        if (wanted and key not in wanted) or (not wanted and path.is_file()) or not p["live"]:
            continue
        t0 = time.time()
        frames: list[dict[str, object]] = []
        for a, b in p["live"]:
            src = sample_frames(video, cfg.detect_fps, (w, h), float(a), float(b - a))
            frames += detect_frames(src, players, ball, layout.masks, (1.0, 1.0), cfg.detect_batch,
                                    (cfg.detect_top_players, cfg.detect_top_balls))  # fmt: skip
        doc = {"point": key, "fps": cfg.detect_fps, "frame_size": [w, h], "live": p["live"],
               "frames": frames}  # fmt: skip
        path.write_text(json.dumps(doc), encoding="utf-8")
        typer.echo(f"{key}: {len(frames)} frames in {time.time() - t0:.0f}s", err=False)


def _broadcast_base(video: Path) -> Path:
    from footvision.video import video_ref

    return outputs_dir() / video_ref(video).video_id / "broadcast"


@broadcast_app.command("pano")
def broadcast_pano(
    video: VideoOpt,
    broadcast: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="configs/broadcast/<name>.yaml")
    ],
    only: Annotated[str, typer.Option(help="Points to run, e.g. '1-3,2-10'; empty = all.")] = "",
    config: ConfigOpt = None,
) -> None:
    """Main-camera frames registered to one reference frame + a panorama (ADR-0038); run
    after `broadcast detect`. Mark the court on pano/mean.jpg, then `broadcast court`.
    Finished steps and points are skipped, so the run can stop and resume."""
    import multiprocessing

    import cv2

    from footvision.broadcast.frames import sample_frames
    from footvision.broadcast.pano import (
        SIZE,
        Features,
        Registrar,
        canvas_of,
        frames_job,
        load_seconds,
        overlay_mask,
        panorama,
        read_image,
        register_seconds,
        save_seconds,
    )
    from footvision.config import load_broadcast_file

    cfg = _config(config, None).broadcast
    layout = load_broadcast_file(broadcast)
    base = _broadcast_base(video)
    report = json.loads((base / "points.json").read_text(encoding="utf-8"))
    if not any(p.get("live") for p in report["points"]):
        raise typer.BadParameter("run `broadcast shots` first: points.json has no live stretches")
    pano_dir = base / "pano"
    sec_dir = pano_dir / "sec"
    sec_dir.mkdir(parents=True, exist_ok=True)
    runs = sorted({(int(a), int(b)) for p in report["points"] for a, b in p.get("live", [])})
    live_s = {s for a, b in runs for s in range(a, b)}
    if not all((sec_dir / f"{s:05d}.jpg").is_file() for s in live_s):
        for t, frame in sample_frames(video, 1.0, SIZE):
            s = round(t)
            if s in live_s:
                cv2.imwrite(str(sec_dir / f"{s:05d}.jpg"), frame)
        typer.echo(f"seconds: {len(live_s)} live seconds saved")
    mask = overlay_mask(layout.masks, layout.frame_size)
    sec_file = pano_dir / "seconds.npz"
    if not sec_file.is_file():
        reg = Registrar(mask, cfg.pano_features, cfg.pano_ratio, cfg.pano_ransac_px,
                        cfg.pano_min_inliers)  # fmt: skip

        def feats(s: int) -> Features | None:
            path = sec_dir / f"{s:05d}.jpg"
            return reg.features(read_image(path, grey=True)) if path.is_file() else None

        ref = cfg.pano_ref_s if cfg.pano_ref_s is not None else runs[0][0]
        hs = register_seconds(runs, ref, feats, reg.match, cfg.pano_keyframes)
        save_seconds(sec_file, ref, hs)
        typer.echo(f"seconds: {len(hs)} of {len(live_s)} registered to second {ref}")
    ref, hs = load_seconds(sec_file)
    canvas_file = pano_dir / "canvas.json"
    if not canvas_file.is_file():
        shift, size = canvas_of(hs.values())
        imgs = ((read_image(sec_dir / f"{s:05d}.jpg"), h)
                for k, (s, h) in enumerate(sorted(hs.items())) if k % 2 == 0)  # fmt: skip
        cv2.imwrite(str(pano_dir / "mean.jpg"), panorama(imgs, mask, shift, size))
        doc = {"ref_s": ref, "offset": [-shift[0, 2], -shift[1, 2]], "size": list(size)}
        canvas_file.write_text(json.dumps(doc), encoding="utf-8")
        typer.echo(f"panorama: {pano_dir / 'mean.jpg'} ({size[0]}x{size[1]})")
    wanted = {s.strip() for s in only.split(",") if s.strip()}
    params = {"features": float(cfg.pano_frame_features), "ratio": cfg.pano_ratio,
              "ransac_px": cfg.pano_ransac_px, "min_inliers": float(cfg.pano_frame_min_inliers),
              "fps": cfg.detect_fps}  # fmt: skip
    jobs = []
    for p in report["points"]:
        key = f"{p['set_no']}-{p['number']}"
        out = pano_dir / "frames" / f"{key}.npz"
        if (wanted and key not in wanted) or (not wanted and out.is_file()) or not p.get("live"):
            continue
        jobs.append((key, str(video.resolve()), p["live"], sec_dir, out, mask, params))
    with multiprocessing.get_context("spawn").Pool(cfg.pano_workers) as pool:
        for key, ok, n in pool.imap_unordered(frames_job, jobs):
            typer.echo(f"{key}: {ok} / {n} frames registered")


@broadcast_app.command("court")
def broadcast_court(
    video: VideoOpt,
    corners: Annotated[
        str,
        typer.Option(
            help="Court corners on pano/mean.jpg: near-left; near-right; far-right; "
            "far-left, as 'x,y;x,y;x,y;x,y'."
        ),
    ],
    config: ConfigOpt = None,
) -> None:
    """Court on the panorama (ADR-0038): writes pano/court.json and pano/court.jpg to check."""
    import cv2
    import numpy as np

    from footvision.broadcast.autotag import court_from_canvas, save_court
    from footvision.broadcast.pano import apply, read_image

    cfg = _config(config, None).broadcast
    pano_dir = _broadcast_base(video) / "pano"
    canvas_file = pano_dir / "canvas.json"
    if not canvas_file.is_file():
        raise typer.BadParameter("run `broadcast pano` first: pano/canvas.json is missing")
    try:
        pts = [tuple(float(v) for v in c.split(",")) for c in corners.split(";")]
    except ValueError as e:
        raise typer.BadParameter(f"corners: {e}") from e
    if len(pts) != 4 or any(len(c) != 2 for c in pts):
        raise typer.BadParameter("corners: four 'x,y' pairs separated by ';'")
    quad = [(c[0], c[1]) for c in pts]
    off = json.loads(canvas_file.read_text(encoding="utf-8"))["offset"]
    court = court_from_canvas(quad, (off[0], off[1]), cfg.court_half_m)
    save_court(pano_dir / "court.json", court, quad)
    img = read_image(pano_dir / "mean.jpg")
    inv = np.linalg.inv(court.h_from_ref)
    for x in np.linspace(-1, 1, 5):  # baselines, net, middle of each half
        line = apply(inv, [(x, 0.0), (x, 1.0)]) - off
        cv2.line(
            img, tuple(int(v) for v in line[0]), tuple(int(v) for v in line[1]), (0, 0, 255), 2
        )
    for y in (0.0, 1.0):
        line = apply(inv, [(-1.0, y), (1.0, y)]) - off
        cv2.line(
            img, tuple(int(v) for v in line[0]), tuple(int(v) for v in line[1]), (0, 0, 255), 2
        )
    cv2.imwrite(str(pano_dir / "court.jpg"), img)
    typer.echo(f"{pano_dir / 'court.json'}; check the lines on {pano_dir / 'court.jpg'}")


@broadcast_app.command("attacks")
def broadcast_attacks(
    video: VideoOpt,
    broadcast: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="configs/broadcast/<name>.yaml")
    ],
    config: ConfigOpt = None,
) -> None:
    """Automatic attack tags (ADR-0039) from detections, registered frames and the court:
    writes pano/events.json and tags_auto.json (shown in the local viewer's 'automatic')."""
    from collections import Counter

    from footvision.broadcast.autotag import (
        auto_tags,
        build_frames,
        events_json,
        load_court,
        point_events,
        rules,
    )
    from footvision.broadcast.detect import point_file
    from footvision.broadcast.pano import load_frames
    from footvision.config import load_broadcast_file

    cfg = _config(config, None).broadcast
    layout = load_broadcast_file(broadcast)
    base = _broadcast_base(video)
    court_file = base / "pano" / "court.json"
    if not court_file.is_file():
        raise typer.BadParameter("run `broadcast court` first: pano/court.json is missing")
    court = load_court(court_file)
    report = json.loads((base / "points.json").read_text(encoding="utf-8"))
    r = rules(cfg)
    events = {}
    for p in report["points"]:
        key = f"{p['set_no']}-{p['number']}"
        det_file = point_file(base / "detections", p)
        reg_file = base / "pano" / "frames" / f"{key}.npz"
        if not det_file.is_file() or not reg_file.is_file():
            continue
        det = json.loads(det_file.read_text(encoding="utf-8"))
        stretches = build_frames(det, load_frames(reg_file), court, layout.masks, cfg)
        events[key] = point_events(stretches, r)
    (base / "pano" / "events.json").write_text(json.dumps(events_json(events)), encoding="utf-8")
    tags_file = base / "tags.json"
    manual = json.loads(tags_file.read_text(encoding="utf-8")) if tags_file.is_file() else {}
    doc, stats = auto_tags(report["points"], events, manual.get("players") or [], cfg)
    (base / "tags_auto.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                                         encoding="utf-8")  # fmt: skip
    kinds = Counter(e.kind for v in events.values() for e in v)
    typer.echo(f"{len(events)} points; crossings {dict(kinds)}; {dict(stats)}")
    typer.echo(f"team 0 side at set start, votes: {doc['team0_side_votes']}")
    if not manual.get("players"):
        typer.echo("no players in tags.json: name the four players in the viewer, then re-run")


# ----------------------------------------------------------------------------- train
ManifestDefault = Path("eval/manifest.yaml")


def _run_dir(video: Path) -> Path:
    from footvision.video import video_ref

    return outputs_dir() / video_ref(video).video_id


@train_app.command("export-ball")
def train_export_ball(
    video: VideoOpt,
    out: Annotated[Path, typer.Option(help="CSV to write.")],
    start: Annotated[int, typer.Option(min=0)] = 0,
    stop: Annotated[int | None, typer.Option(min=1)] = None,
) -> None:
    """Pre-annotation: the current ball track as a TrackNet CSV (Frame,Visibility,X,Y)."""
    from footvision.stages.ball import read_ball_parquet
    from footvision.training.preannotate import ball_to_tracknet, write_tracknet_csv

    path = _run_dir(video) / "ball" / "ball.parquet"
    if not path.is_file():
        raise typer.BadParameter(f"no {path}: run `footvision run --stage ball` first")
    df = ball_to_tracknet(read_ball_parquet(path), start, stop)
    write_tracknet_csv(df, out)
    typer.echo(f"{out}: {len(df)} frames, {int(df['Visibility'].sum())} with a ball")


@train_app.command("court-set")
def train_court_set(
    dir: Annotated[
        Path,
        typer.Option("--dir", exists=True, file_okay=False, help="court keypoints COCO export."),
    ] = Path("data/roboflow/court-keypoints-v4"),
    out: Annotated[Path, typer.Option(help="Training set folder (replaced).")] = Path(
        "data/training/court"
    ),
    zip_to: Annotated[Path | None, typer.Option("--zip", help="Also zip it for Colab.")] = Path(
        "data/training/court_keypoints.zip"
    ),
) -> None:
    """Court keypoint set (4 corners + 2 net posts) at 16:9 for the Colab notebook (ADR-0033)."""
    import shutil

    from footvision.training.court_keypoints import build_court_set

    summary = build_court_set(dir, out)
    typer.echo(json.dumps(summary, indent=2))
    if zip_to is not None:
        archive = shutil.make_archive(str(zip_to.with_suffix("")), "zip", out.parent, out.name)
        typer.echo(f"{archive}: {Path(archive).stat().st_size / 1e6:.0f} MB")


@train_app.command("inspect-coco")
def train_inspect_coco(
    dir: Annotated[
        Path, typer.Option("--dir", exists=True, file_okay=False, help="Roboflow COCO export.")
    ],
    seq_len: Annotated[int, typer.Option(min=2, help="TrackNet sequence length.")] = 8,
    out: Annotated[Path | None, typer.Option(help="Also write the summary JSON here.")] = None,
    config: ConfigOpt = None,
) -> None:
    """Summarise a third-party COCO export: classes, originals, sequences, leakage."""
    from footvision.training.coco_inspect import inspect

    summary = inspect(dir, _config(config, None).training, seq_len)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@train_app.command("detector")
def train_detector(
    dir: Annotated[
        Path, typer.Option("--dir", exists=True, file_okay=False, help="Roboflow COCO export.")
    ],
    class_name: Annotated[str, typer.Option(help="The single class to train.")] = "player",
    keep: Annotated[str, typer.Option(help="Comma-separated source classes; empty = all.")] = "",
    work_dir: Annotated[Path, typer.Option(help="Merged one-class dataset.")] = Path(
        "data/training/players"
    ),
    output_dir: Annotated[Path, typer.Option()] = Path("runs/rfdetr_players"),
    model_size: Annotated[str, typer.Option(help="RF-DETR size (COCO checkpoint).")] = "medium",
    epochs: Annotated[int, typer.Option(min=1)] = 20,
    batch_size: Annotated[int, typer.Option(min=1)] = 4,
    grad_accum_steps: Annotated[int, typer.Option(min=1)] = 4,
    lr: float = 1e-4,
    device: Annotated[str, typer.Option(help="auto / cpu / mps / cuda")] = "auto",
    limit: Annotated[int | None, typer.Option(min=1, help="Images per split (smoke run).")] = None,
    drop_twins: Annotated[
        bool, typer.Option(help="Leave out train frames near-identical to a valid/test frame.")
    ] = True,
    resolution: Annotated[
        int | None, typer.Option(min=32, help="Square input size; multiple of 32.")
    ] = None,
    dry_run: Annotated[bool, typer.Option(help="Build the dataset and print the config.")] = False,
    config: ConfigOpt = None,
) -> None:
    """Fine-tune RF-DETR on a COCO export merged into one class (e.g. players only)."""
    import shutil

    from footvision.paths import weights_dir
    from footvision.training.detector import (
        DetectorTraining,
        merge_classes,
        train,
        twin_exclusions,
    )
    from footvision.weights import RFDETR_SOURCES, verified_path

    if resolution is not None and resolution % 32:
        raise typer.BadParameter("--resolution must be a multiple of 32")
    exclude = twin_exclusions(dir, _config(config, None).training) if drop_twins else set()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    summary = merge_classes(
        dir, work_dir, class_name, {k for k in keep.split(",") if k} or None, limit, exclude
    )
    spec = DetectorTraining(
        model_size=model_size,
        weights=verified_path(weights_dir() / RFDETR_SOURCES[model_size].filename),
        dataset_dir=work_dir,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        device=device,
        resolution=resolution,
    )
    report = {
        "dataset": summary,
        "dropped_train_twins": len(exclude),
        "model": {**spec.model_kwargs(), "size": model_size},
        "train": spec.train_kwargs(),
    }
    typer.echo(json.dumps(report, indent=2))
    if not dry_run:
        train(spec)


@train_app.command("hard-examples")
def train_hard_examples(
    video: VideoOpt,
    out_dir: Annotated[Path, typer.Option(help="Output folder (clips/ + hard_examples.json).")],
    config: ConfigOpt = None,
    manifest: ManifestOpt = ManifestDefault,
    cut: Annotated[bool, typer.Option(help="Cut the clips (needs ffmpeg).")] = True,
) -> None:
    """Rank windows where the ball model struggles; cut them with pre-filled CSVs."""
    from footvision.evaluation.manifest import load_manifest, resolve_relative
    from footvision.paths import project_root
    from footvision.stages.ball import read_ball_parquet
    from footvision.stages.probe import load_probe
    from footvision.training.guard import check_training_video
    from footvision.training.hard_examples import extract
    from footvision.video import video_ref

    base = project_root()
    check_training_video(video, load_manifest(resolve_relative(base, manifest)), base)
    ref = video_ref(video)
    run = outputs_dir() / ref.video_id
    ball_path = run / "ball" / "ball.parquet"
    if not ball_path.is_file():
        raise typer.BadParameter(f"no {ball_path}: run `footvision run --stage ball` first")
    probe = load_probe(run / "probe" / "probe.json")
    rallies_path = run / "rally" / "rallies.json"
    spans = (
        [
            (r["start_frame"], r["end_frame"])
            for r in json.loads(rallies_path.read_text())["rallies"]
        ]
        if rallies_path.is_file()
        else [(0, probe.n_frames - 1)]
    )
    summary = extract(
        ref, read_ball_parquet(ball_path), spans, probe.fps, _config(config, None).training,
        out_dir, cut=cut,
    )  # fmt: skip
    typer.echo(f"{len(summary['clips'])} clips -> {out_dir}")


@train_app.command("dataset")
def train_dataset(
    spec: Annotated[Path, typer.Option(exists=True, help="Training set YAML.")],
    out_dir: Annotated[Path, typer.Option(help="Dataset root (TrackNet layout).")] = Path(
        "data/tracknet_training"
    ),
    config: ConfigOpt = None,
    manifest: ManifestOpt = ManifestDefault,
    frames: Annotated[bool, typer.Option(help="Extract PNG frames.")] = True,
) -> None:
    """Build the TrackNet training layout; refuses any test-set video (path or content)."""
    from footvision.evaluation.manifest import load_manifest, resolve_relative
    from footvision.paths import project_root
    from footvision.training.dataset import build_dataset, load_spec

    base = project_root()
    meta = build_dataset(
        load_spec(spec), out_dir, load_manifest(resolve_relative(base, manifest)), base,
        _config(config, None).training, extract_frames=frames,
    )  # fmt: skip
    used = [v for v in meta["videos"] if "rally_id" in v]
    typer.echo(f"{len(used)} clips ({len(meta['videos']) - len(used)} skipped) -> {out_dir}")


@train_app.command("finetune")
def train_finetune(
    dataset_dir: Annotated[Path, typer.Option(help="Built dataset root.")] = Path(
        "data/tracknet_training"
    ),
    pretrained: Annotated[Path, typer.Option(help="Starting checkpoint.")] = Path(
        "weights/tracknet_best.pt"
    ),
    save_dir: Annotated[Path, typer.Option()] = Path("runs/tracknet_footvolley"),
    epochs: Annotated[int, typer.Option(min=1)] = 30,
    batch_size: Annotated[int, typer.Option(min=1)] = 10,
    lr: float = 1e-4,
    val_rallies: Annotated[int, typer.Option(min=0)] = 0,
    fast: Annotated[bool, typer.Option(help="Use preprocessed .npz data.")] = False,
    manifest: ManifestOpt = ManifestDefault,
    dry_run: Annotated[bool, typer.Option(help="Print the command only.")] = False,
) -> None:
    """Fine-tune TrackNetV3 (upstream script, WBCE) on a GPU machine."""
    import subprocess

    from footvision.evaluation.manifest import load_manifest, resolve_relative
    from footvision.paths import project_root
    from footvision.training.finetune import FinetuneArgs, check_dataset, command

    base = project_root()
    n = check_dataset(dataset_dir, load_manifest(resolve_relative(base, manifest)), base)
    cmd = command(
        FinetuneArgs(dataset_dir, pretrained, save_dir, epochs, batch_size, lr, val_rallies, fast)
    )
    typer.echo(f"{n} training clips pass the test-set guard")
    typer.echo(" ".join(cmd))
    if not dry_run:
        raise typer.Exit(subprocess.run(cmd, check=False).returncode)


if __name__ == "__main__":
    app()
