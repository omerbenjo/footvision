import { describe, expect, it } from "vitest";
import type { PlayerConsent } from "./api";
import { addClick, complete, emptyClicks, nextLabel, toImagePx, toRequest, undoClick } from "./calibration";
import { toSvg, viewBox } from "./court";
import { clock } from "./labels";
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
