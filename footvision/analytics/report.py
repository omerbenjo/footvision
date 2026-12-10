"""Match report (spec user flow step 6): summary, 3-5 insights with clips, a court map with
heatmaps and landing points, and the comparison with the same players' previous matches.

`report.json` is what the API/web app serve; `report.html` is a self-contained page of the
same content (no external assets) for sharing or offline viewing.
"""

from __future__ import annotations

import html
from typing import Any

SLOT_COLORS = {"A1": "#1f6feb", "A2": "#58a6ff", "B1": "#d1242f", "B2": "#ff8182"}
PX_PER_M = 22.0
PAD_M = 2.0

TEXT = {
    "he": {
        "title": "דוח משחק",
        "summary": "סיכום",
        "points": "נקודות",
        "rallies": "ראלים",
        "decided": "הוכרעו",
        "uncertain": "נחיתות על הקו (לא נספרות באחוזים)",
        "low": "אמינות נמוכה: הסרטון מתחת ל-50fps או 1080p",
        "insights": "תובנות",
        "none": "אין מספיק נתונים לתובנות במשחק הזה.",
        "court": "מפת מגרש",
        "court_note": "צבע = זמן שהייה בזמן משחק; עיגול = נחיתת הגשה, משולש = נחיתת התקפה",
        "players": "שחקנים",
        "distance": "מרחק בזמן משחק (מ')",
        "touches": "נגיעות",
        "serve": "ניצחון בהגשה",
        "reception": "ניצחון בקבלה",
        "parts": "איברים",
        "history": "השוואה למשחקים קודמים",
        "team": "קבוצה",
    },
    "en": {
        "title": "Match report",
        "summary": "Summary",
        "points": "Points",
        "rallies": "Rallies",
        "decided": "decided",
        "uncertain": "landings on the line (excluded from percentages)",
        "low": "Low reliability: video below 50 fps or 1080p",
        "insights": "Insights",
        "none": "Not enough data for insights in this match.",
        "court": "Court map",
        "court_note": "colour = time spent during play; circle = serve landing, triangle = attack",
        "players": "Players",
        "distance": "Distance in play (m)",
        "touches": "Touches",
        "serve": "Won on serve",
        "reception": "Won on reception",
        "parts": "Body parts",
        "history": "Compared with previous matches",
        "team": "Team",
    },
}


def build_report(
    stats: dict[str, Any],
    insights: list[dict[str, Any]],
    wording_meta: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    teams = stats["teams"]
    return {
        "video_id": stats["video_id"],
        "pipeline_version": stats["pipeline_version"],
        "low_reliability": stats["low_reliability"],
        "court_size_m": stats.get("court_size_m"),
        "names": stats["names"],
        "summary": {
            "points": {t: teams[t]["points_won"] for t in ("A", "B")},
            "rallies": stats["rallies"],
            "decided_rallies": stats["decided_rallies"],
            "excluded_uncertain": stats["excluded_uncertain"],
            "end_reasons": stats["end_reasons"],
        },
        "insights": insights,
        "wording": wording_meta,
        "players": {
            s: {
                "name": stats["names"].get(s, s),
                "distance_in_play_m": p["distance_in_play_m"],
                "touches": p["touches"],
                "touches_by_body_part": p["touches_by_body_part"],
                "serve_win_pct": p["serves"]["win_pct"],
                "reception_win_pct": p["receptions"]["win_pct"],
                "shark_attacks": p["shark_attacks"],
                "serve_landing": p["serves"]["landing"],
                "attack_landing": p["attacks"]["landing"],
                "heatmap": p["heatmap"],
            }
            for s, p in stats["players"].items()
        },
        "history": history or [],
    }


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:g}%"


def court_svg(stats: dict[str, Any]) -> str:
    s = float(stats["court_size_m"])
    w, h = (s + 2 * PAD_M) * PX_PER_M, (2 * s + 2 * PAD_M) * PX_PER_M

    def X(x: float) -> float:  # noqa: N802 - court x -> svg x
        return (x + PAD_M) * PX_PER_M

    def Y(y: float) -> float:  # noqa: N802 - court y (near baseline at 0) -> svg y (far at top)
        return h - (y + PAD_M) * PX_PER_M

    parts = [f'<svg viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}" role="img">']
    parts.append(f'<rect width="{w:.0f}" height="{h:.0f}" fill="#f3e7c9"/>')
    for slot, p in stats["players"].items():
        hm = p["heatmap"]
        cells = hm["seconds"]
        peak = max((max(row) for row in cells if row), default=0.0) or 1.0
        x0, y0 = hm["origin"]
        c = hm["cell_m"]
        for i, row in enumerate(cells):
            for j, v in enumerate(row):
                if v <= 0:
                    continue
                cx, cy = x0 + i * c, y0 + j * c
                parts.append(
                    f'<rect x="{X(cx):.1f}" y="{Y(cy + c):.1f}" width="{c * PX_PER_M:.1f}" '
                    f'height="{c * PX_PER_M:.1f}" fill="{SLOT_COLORS[slot]}" '
                    f'fill-opacity="{0.08 + 0.5 * v / peak:.2f}"/>'
                )
    parts.append(
        f'<rect x="{X(0):.1f}" y="{Y(2 * s):.1f}" width="{s * PX_PER_M:.1f}" '
        f'height="{2 * s * PX_PER_M:.1f}" fill="none" stroke="#fff" stroke-width="3"/>'
    )
    parts.append(
        f'<line x1="{X(-0.5):.1f}" y1="{Y(s):.1f}" x2="{X(s + 0.5):.1f}" y2="{Y(s):.1f}" '
        'stroke="#333" stroke-width="3" stroke-dasharray="6 3"/>'
    )
    for slot, p in stats["players"].items():
        col = SLOT_COLORS[slot]
        for x, y in p["serves"]["landing"]:
            parts.append(
                f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="5" fill="{col}" stroke="#000"/>'
            )
        for x, y in p["attacks"]["landing"]:
            a, b = X(x), Y(y)
            parts.append(
                f'<polygon points="{a:.1f},{b - 6:.1f} {a - 6:.1f},{b + 5:.1f} '
                f'{a + 6:.1f},{b + 5:.1f}" fill="{col}" stroke="#000"/>'
            )
    parts.append("</svg>")
    return "".join(parts)


def render_html(report: dict[str, Any], stats: dict[str, Any], lang: str) -> str:
    t = TEXT[lang]
    e = html.escape
    names = report["names"]
    pts = report["summary"]["points"]
    team_name = {
        k: f"{e(names.get(k + '1', k + '1'))} & {e(names.get(k + '2', k + '2'))}"
        for k in ("A", "B")
    }
    out = [
        f'<!DOCTYPE html><html lang="{lang}" dir="{"rtl" if lang == "he" else "ltr"}"><head>',
        '<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{t['title']}</title><style>",
        "body{font-family:system-ui,-apple-system,'Segoe UI',Arial,sans-serif;margin:0;"
        "background:#fafafa;color:#1b1f24}main{max-width:960px;margin:auto;padding:24px}"
        "h1{margin:0 0 4px}h2{margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:6px}"
        ".score{display:flex;gap:24px;align-items:center;font-size:20px}"
        ".score b{font-size:40px}.card{background:#fff;border:1px solid #e3e3e3;"
        "border-radius:10px;padding:16px;margin:12px 0}.card h3{margin:0 0 6px}"
        "video{width:100%;max-width:440px;border-radius:6px;margin:6px 6px 0 0}"
        "table{border-collapse:collapse;width:100%;background:#fff}td,th{padding:6px 8px;"
        "border-bottom:1px solid #eee;text-align:start}.warn{background:#fff4ce;padding:8px;"
        "border-radius:6px}.muted{color:#666;font-size:13px}.dot{display:inline-block;"
        "width:10px;height:10px;border-radius:50%;margin-inline-end:6px}",
        "</style></head><body><main>",
        f"<h1>{t['title']}</h1><div class='muted'>{e(report['video_id'])} · "
        f"pipeline {e(report['pipeline_version'])}</div>",
    ]
    if report["low_reliability"]:
        out.append(f"<p class='warn'>{t['low']}</p>")
    s = report["summary"]
    out += [
        f"<h2>{t['summary']}</h2><div class='score'>",
        f"<span>{team_name['A']}</span><b>{pts['A']}</b><span>:</span><b>{pts['B']}</b>"
        f"<span>{team_name['B']}</span></div>",
        f"<p>{t['rallies']}: {s['rallies']} ({t['decided']}: {s['decided_rallies']}) · "
        f"{t['uncertain']}: {s['excluded_uncertain']}</p>",
        f"<h2>{t['insights']}</h2>",
    ]
    if not report["insights"]:
        out.append(f"<p>{t['none']}</p>")
    for ins in report["insights"]:
        out.append(f"<div class='card'><h3>{e(ins['title'])}</h3><p>{e(ins['text'])}</p>")
        for clip in ins.get("clips", []):
            out.append(f"<video controls preload='metadata' src='{e(clip['path'])}'></video>")
        out.append("</div>")
    out += [
        f"<h2>{t['court']}</h2><p class='muted'>{t['court_note']}</p>",
        court_svg(stats),
        f"<h2>{t['players']}</h2><table><tr><th></th><th>{t['team']}</th>"
        f"<th>{t['distance']}</th><th>{t['touches']}</th><th>{t['serve']}</th>"
        f"<th>{t['reception']}</th><th>{t['parts']}</th></tr>",
    ]
    for slot, p in report["players"].items():
        parts = ", ".join(f"{k} {v}" for k, v in sorted(p["touches_by_body_part"].items()))
        out.append(
            f"<tr><td><span class='dot' style='background:{SLOT_COLORS[slot]}'></span>"
            f"{e(p['name'])}</td><td>{slot[0]}</td><td>{p['distance_in_play_m']}</td>"
            f"<td>{p['touches']}</td><td>{_pct(p['serve_win_pct'])}</td>"
            f"<td>{_pct(p['reception_win_pct'])}</td><td>{e(parts)}</td></tr>"
        )
    out.append("</table>")
    if report["history"]:
        out.append(f"<h2>{t['history']}</h2><table>")
        keys = list(report["history"][0])
        out.append("<tr>" + "".join(f"<th>{e(str(k))}</th>" for k in keys) + "</tr>")
        for row in report["history"]:
            out.append("<tr>" + "".join(f"<td>{e(str(row[k]))}</td>" for k in keys) + "</tr>")
        out.append("</table>")
    out.append("</main></body></html>")
    return "\n".join(out)
