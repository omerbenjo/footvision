from __future__ import annotations

from footvision.broadcast.attacks import (
    AttackRules,
    Cand,
    Frame,
    PlayerObs,
    clean_candidates,
    find_events,
    track_ball,
    zone_of,
)

RULES = AttackRules(attack_max_m=1.5, half_m=9.0, serve_min_x=0.9, touch_max=0.3,
                    before_s=1.0, deep_from=0.5, out_tol=0.02)  # fmt: skip


def test_zone_of_mirrors_line_and_cross() -> None:
    assert zone_of((0.3, 0.1), attacker_y=0.2, deep_from=0.5) == 1  # short, attacker's line
    assert zone_of((0.8, 0.9), attacker_y=0.2, deep_from=0.5) == 6  # deep cross
    assert zone_of((-0.8, 0.9), attacker_y=0.8, deep_from=0.5) == 4  # deep line, far attacker
    assert zone_of((0.2, 0.5), attacker_y=0.8, deep_from=0.5) == 2


def test_clean_candidates_drops_masked_static_and_weak() -> None:
    logo = Cand(960, 1014, 130, 0.9)
    frames = [[logo, Cand(500 + 40 * k, 300, 30, 0.6), Cand(10, 10, 30, 0.05)] for k in range(10)]
    out = clean_candidates(frames, [(895, 955, 1025, 1075)], 0.1, (8, 90), 6, 0.3)
    assert all(len(cs) == 1 and cs[0].v == 300 for cs in out)
    still = [[Cand(700, 200, 30, 0.8)] for _ in range(10)]
    assert clean_candidates(still, [], 0.1, (8, 90), 6, 0.3) == [[] for _ in range(10)]


def test_track_ball_prefers_smooth_path() -> None:
    frames = [[Cand(100 + 50 * k, 400, 30, 0.6), Cand(1500, 100 + 300 * (k % 2), 30, 0.7)]
              for k in range(6)]  # fmt: skip
    path = track_ball(frames, dt=0.1, max_speed_px=2000, miss_cost=3.0)
    assert [c.u if c else None for c in path] == [100, 150, 200, 250, 300, 350]


def _p(x: float, y: float, box: tuple[float, float, float, float]) -> PlayerObs:
    return PlayerObs(box, (x, y), 0.9)


def test_attack_near_net_lands_deep_cross() -> None:
    attacker = _p(-0.1, 0.2, (800, 500, 860, 700))  # 0.9 m from the net, near sideline
    frames = [
        Frame(0.0, (830, 520), -1, (attacker,)),
        Frame(0.1, (900, 500), -1, (attacker,)),
        Frame(0.2, (1000, 520), 1, (attacker,), (0.3, 0.6)),
        Frame(0.3, (1100, 600), 1, (attacker,), (0.7, 0.85)),
        Frame(0.4, (1150, 650), 1, (attacker,), (0.8, 0.9)),  # lowest point: lands
        Frame(0.5, (1160, 640), 1, (attacker,), (0.85, 0.9)),
    ]
    (ev,) = find_events(frames, RULES, first_in_point=False)
    assert (ev.kind, ev.outcome, ev.zone, ev.defended) == ("attack", "zone", 6, False)
    assert ev.t_touch == 0.0 and ev.from_side == -1


def test_serve_free_ball_and_dug_attack() -> None:
    server = _p(-0.95, 0.5, (100, 500, 150, 650))
    receiver = _p(0.6, 0.4, (1300, 500, 1360, 680))
    frames = [
        Frame(0.0, (120, 510), -1, (server, receiver)),
        Frame(0.5, (900, 300), -1, (server, receiver)),
        Frame(0.6, (1000, 320), 1, (server, receiver)),
        Frame(1.0, (1330, 560), 1, (server, receiver)),  # receiver touches: sends it back
        Frame(1.5, (950, 300), 1, (server, receiver)),
        Frame(1.6, (850, 320), -1, (server, receiver)),
    ]
    first, second = find_events(frames, RULES, first_in_point=True)
    assert first.kind == "serve"
    assert second.kind == "free" and second.from_side == 1  # sent from 5.4 m
    out = find_events(frames, RULES, first_in_point=False)[0]
    assert out.kind == "free" and out.defended and out.zone == 5  # deep middle, dug there
