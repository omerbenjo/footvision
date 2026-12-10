// Dev-server only: serves local analysis results to the #/local screens, with no API, login
// or Docker. Reads outputs/<id>/broadcast/points.json, streams the match video it names
// (only from the project's data/ folder) and stores review marks and attack tags next to
// the results (review.json, tags.json); tags_auto.json (automatic tagging) is read-only.
import fs from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import path from "node:path";
import type { Plugin } from "vite";

const ID = /^[a-z0-9][a-z0-9-]{0,80}$/;

function sendJson(res: ServerResponse, status: number, body: unknown): void {
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(JSON.stringify(body));
}

function streamVideo(req: IncomingMessage, res: ServerResponse, file: string): void {
  const size = fs.statSync(file).size;
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
  res.setHeader("Accept-Ranges", "bytes");
  res.setHeader("Content-Type", "video/mp4");
  if (!m || (m[1] === "" && m[2] === "")) {
    res.setHeader("Content-Length", String(size));
    fs.createReadStream(file).pipe(res);
    return;
  }
  const start = m[1] === "" ? Math.max(0, size - Number(m[2])) : Number(m[1]);
  const end = m[1] !== "" && m[2] !== "" ? Math.min(Number(m[2]), size - 1) : size - 1;
  if (start > end || start >= size) {
    res.statusCode = 416;
    res.setHeader("Content-Range", `bytes */${size}`);
    res.end();
    return;
  }
  res.statusCode = 206;
  res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
  res.setHeader("Content-Length", String(end - start + 1));
  fs.createReadStream(file, { start, end }).pipe(res);
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (c: Buffer) => {
      body += c.toString("utf8");
      if (body.length > 2_000_000) reject(new Error("body too large"));
    });
    req.on("end", () => resolve(body));
    req.on("error", reject);
  });
}

export function localData(root: string): Plugin {
  const outputs = path.join(root, "outputs");
  const data = path.join(root, "data") + path.sep;
  const pointsFile = (id: string) => path.join(outputs, id, "broadcast", "points.json");

  return {
    name: "footvision-local-data",
    configureServer(server) {
      server.middlewares.use("/local-data", (req, res) => {
        void (async () => {
          const parts = (req.url ?? "/").split("?")[0].split("/").filter(Boolean);
          if (parts.length === 1 && parts[0] === "index.json") {
            const ids = fs.existsSync(outputs) ? fs.readdirSync(outputs) : [];
            const items = ids
              .filter((id) => ID.test(id) && fs.existsSync(pointsFile(id)))
              .map((id) => {
                const p = JSON.parse(fs.readFileSync(pointsFile(id), "utf8"));
                return { id, broadcast: p.broadcast, teams: p.teams ?? [], points: p.points.length };
              });
            return sendJson(res, 200, items);
          }
          const [id, what] = parts;
          if (!id || !ID.test(id) || !fs.existsSync(pointsFile(id))) {
            return sendJson(res, 404, { detail: "no such analysis" });
          }
          if (what === "points.json") {
            return sendJson(res, 200, JSON.parse(fs.readFileSync(pointsFile(id), "utf8")));
          }
          if (what === "video") {
            // A browser copy (720p, regular MP4) if one was made: downloads are often
            // fragmented MP4, which Safari does not play when streamed.
            const web = path.join(outputs, id, "broadcast", "video_web.mp4");
            if (fs.existsSync(web)) return streamVideo(req, res, web);
            const video = path.resolve(String(JSON.parse(fs.readFileSync(pointsFile(id), "utf8")).video ?? ""));
            if (!video.startsWith(data) || !fs.existsSync(video)) {
              return sendJson(res, 404, { detail: "video not found under data/" });
            }
            return streamVideo(req, res, video);
          }
          if (what === "tags_auto") {
            const file = path.join(outputs, id, "broadcast", "tags_auto.json");
            return sendJson(res, 200, fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {});
          }
          if (what === "review" || what === "tags") {
            const file = path.join(outputs, id, "broadcast", `${what}.json`);
            if (req.method === "PUT") {
              const body = JSON.parse(await readBody(req));
              fs.writeFileSync(file, JSON.stringify(body, null, 2), "utf8");
              return sendJson(res, 200, { ok: true });
            }
            return sendJson(res, 200, fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {});
          }
          return sendJson(res, 404, { detail: "unknown path" });
        })().catch((e: unknown) => sendJson(res, 500, { detail: String(e) }));
      });
    },
  };
}
