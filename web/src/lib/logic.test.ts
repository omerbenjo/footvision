import { describe, expect, it } from "vitest";
import type { PlayerConsent } from "./api";
import { addClick, complete, emptyClicks, nextLabel, toImagePx, toRequest, undoClick } from "./calibration";
import { toSvg, viewBox } from "./court";
import { clock } from "./labels";
import { fmtTime, playWindow, sets, teamNames, type LocalPoint } from "./local";
import { defaultPlayers, plainTags, summarise, taggedCount, type AutoTags, type Tags } from "./tags";
import { parse, screenFor } from "./route";
import { slices, uploadParts } from "./upload";
import { consentProblems } from "../screens/Upload";
import { assignmentProblems } from "../screens/Players";

const MiB = 1 << 20;

describe("upload", () => {
  const parts = [1, 2, 3].map((n) => ({ part_number: n, url: `u${n}` }));

  it("slices the file into parts, last one short", () => {
    const s = slices(10 * MiB + 5, 5 * MiB, parts);
    expect(s.map((x) => [x.start, x.end])).toEqual([[0, 5 * MiB], [5 * MiB, 10 * MiB], [10 * MiB, 10 * MiB + 5]]);
  });

  it("uploads every part, retries failures, returns sorted ETags", async () => {
    const file = new Blob([new Uint8Array(10 * MiB + 5)]);
    const fails = new Map([["u2", 1]]);
    const seen: number[] = [];
    const out = await uploadParts(file, 5 * MiB, parts, {
      concurrency: 2,
      onProgress: (b) => seen.push(b),
      put: async (url) => {
        const left = fails.get(url) ?? 0;
        if (left > 0) {
          fails.set(url, left - 1);
          throw new Error("network");
        }
        return `"etag-${url}"`;
      },
    });
    expect(out).toEqual([
      { part_number: 1, etag: '"etag-u1"' },
      { part_number: 2, etag: '"etag-u2"' },
      { part_number: 3, etag: '"etag-u3"' },
    ]);
    expect(seen.at(-1)).toBe(file.size);
  });

  it("gives up after the retries", async () => {
    const file = new Blob([new Uint8Array(10)]);
    await expect(
      uploadParts(file, 5 * MiB, parts.slice(0, 1), { retries: 1, put: async () => { throw new Error("down"); } }),
    ).rejects.toThrow("down");
  });
});

describe("calibration clicks", () => {
  it("collects 6 points in order, then stops", () => {
    let c = emptyClicks();
    expect(nextLabel(c)).toBe("פינה קרובה שמאל");
    for (let i = 0; i < 7; i++) c = addClick(c, [i, i]);
    expect(complete(c)).toBe(true);
    expect(c.points).toHaveLength(6);
    expect(toRequest(c)).toEqual({ corners_px: [[0, 0], [1, 1], [2, 2], [3, 3]], net_top_px: [[4, 4], [5, 5]] });
    expect(complete(undoClick(c))).toBe(false);
  });

  it("maps a click on a scaled image to frame pixels", () => {
    const p = toImagePx(150, 100, { left: 50, top: 50, width: 960, height: 540 }, { width: 1920, height: 1080 });
    expect(p).toEqual([200, 100]);
  });
});

describe("court diagram", () => {
  it("puts the near baseline at the bottom and the far one at the top", () => {
    const b = { size: 8, margin: 1, scale: 10 };
    expect(viewBox(b)).toEqual([100, 180]);
    expect(toSvg(b, 0, 0)).toEqual([10, 170]);
    expect(toSvg(b, 8, 16)).toEqual([90, 10]);
  });
});

describe("routing and labels", () => {
  it("parses hashes and routes by status", () => {
    expect(parse("#/m/abc/report")).toEqual(["m", "abc", "report"]);
    expect(parse("")).toEqual([]);
    expect(screenFor("x", "uploaded")).toBe("/m/x/calibrate");
    expect(screenFor("x", "processing")).toBe("/m/x/status");
    expect(screenFor("x", "done")).toBe("/m/x/report");
  });

  it("formats frame times", () => {
    expect(clock(3725, 50)).toBe("1:14");
    expect(clock(12, null)).toBe("#12");
  });
});

describe("form validation", () => {
  const players = (over: Partial<PlayerConsent> = {}): PlayerConsent[] =>
    (["A1", "A2", "B1", "B2"] as const).map((slot, i) => ({
      slot, name: `p${i}`, consent: true, adult: true, training_consent: false, ...(i === 0 ? over : {}),
    }));

  it("requires every consent and a parent for minors", () => {
    expect(consentProblems(players())).toEqual([]);
    expect(consentProblems(players({ consent: false }))).toHaveLength(1);
    expect(consentProblems(players({ adult: false }))).toHaveLength(1);
    expect(consentProblems(players({ adult: false, guardian_name: "mom", guardian_consent: true }))).toEqual([]);
  });

  it("requires each final slot exactly once", () => {
    const ok = { A1: { name: "a", slot: "B1" as const }, A2: { name: "b", slot: "B2" as const },
                 B1: { name: "c", slot: "A1" as const }, B2: { name: "d", slot: "A2" as const } };
    expect(assignmentProblems(ok)).toEqual([]);
    expect(assignmentProblems({ ...ok, B2: { name: "d", slot: "A1" } })).toHaveLength(1);
  });
});


function pt(set_no: number, number: number, before: [number, number], after: [number, number]): LocalPoint {
  return { set_no, number, before, after, winner: after[0] > before[0] ? 0 : 1, score_change_s: 100,
           rally_start_s: null, rally_end_s: null, note: "" };
}

describe("local broadcast results", () => {
  it("counts points the scoreboard implies but no row covers", () => {
    const s = sets([pt(1, 1, [0, 1], [1, 1]), pt(1, 2, [1, 1], [1, 3]), pt(2, 1, [0, 0], [1, 0])]);
    expect(s.map((x) => [x.set_no, x.missing, x.final])).toEqual([[1, 2, [1, 3]], [2, 0, [1, 0]]]);
  });
  it("plays the rally window, else the 25 s before the change", () => {
    expect(playWindow(pt(1, 1, [0, 0], [1, 0]))).toEqual([74, 102]);
    expect(playWindow({ ...pt(1, 1, [0, 0], [1, 0]), rally_start_s: 80, rally_end_s: 95 })).toEqual([79, 97]);
  });
  it("names teams and formats times", () => {
    expect(teamNames({ broadcast: "b", points: [], flagged: 0, teams: ["top row", "bottom row"] })[0]).toContain("העליונה");
    expect(teamNames({ broadcast: "b", points: [], flagged: 0, teams: ["A", "B"] })).toEqual(["A", "B"]);
    expect(fmtTime(605.4)).toBe("10:05");
    expect(fmtTime(null)).toBe("—");
  });
});

describe("attack tags", () => {
  const players = defaultPlayers(["Indio e Felipe", "Iago e Beguinha"]);
  it("splits team names into players", () => {
    expect(players.map((p) => [p.name, p.team])).toEqual([["Indio", 0], ["Felipe", 0], ["Iago", 1], ["Beguinha", 1]]);
    expect(defaultPlayers(["A", "B"])[1].name).toBe("A 2");
  });
  it("counts zones, outs, net, free balls, shark and points", () => {
    // point 1-1: Iago attacks zone 3, Indio digs and attacks zone 6 -> top team (Indio) wins
    // point 1-2: Iago attacks out -> top team wins; point 1-3: Felipe free ball, Beguinha shark to 4, bottom wins
    const pts = [pt(1, 1, [0, 0], [1, 0]), pt(1, 2, [1, 0], [2, 0]), pt(1, 3, [2, 0], [2, 1])];
    const tags: Tags = {
      players,
      points: {
        "1-1": { attacks: [
          { player: 2, outcome: { kind: "zone", zone: 3 }, defended: true },
          { player: 0, outcome: { kind: "zone", zone: 6 }, defended: false },
        ] },
        "1-2": { attacks: [{ player: 2, outcome: { kind: "out" }, defended: false }], netFoul: 3 },
        "1-3": { attacks: [
          { player: 1, outcome: { kind: "free" }, defended: false },
          { player: 3, outcome: { kind: "shark", zone: 4 }, defended: false },
        ] },
      },
    };
    const s = summarise(pts, tags);
    expect(s[2].zones[2]).toEqual({ count: 1, points: 0 });
    expect([s[2].attacks, s[2].out, s[2].defended, s[2].points]).toEqual([2, 1, 1, 0]);
    expect([s[0].zones[5].points, s[0].points, s[0].attacks]).toEqual([1, 1, 1]);
    expect([s[1].free, s[1].attacks]).toEqual([1, 0]);
    expect([s[3].shark[3], s[3].sharkPoints, s[3].attacks, s[3].netFouls]).toEqual([1, 1, 0, 1]);
    expect(taggedCount(tags)).toBe(3);
  });
});

describe("auto tags", () => {
  it("drop time and doubts when used as plain tags", () => {
    const players = defaultPlayers(["A e B", "C e D"]);
    const auto: AutoTags = { players, points: { "1-1": { attacks: [
      { player: 1, outcome: { kind: "zone", zone: 4 }, defended: false, t: 12.3, unsure: ["שחקן"] },
    ] } } };
    const plain = plainTags(auto, players);
    expect(plain.points["1-1"].attacks).toEqual([{ player: 1, outcome: { kind: "zone", zone: 4 }, defended: false }]);
    expect(taggedCount(plain)).toBe(1);
  });
});
