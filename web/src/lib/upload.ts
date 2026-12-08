// Browser -> S3 multipart upload with presigned part URLs (the video never passes through
// the API). The bucket's CORS must allow PUT and expose the ETag header.

import type { UploadPart } from "./api";

export interface PartSlice {
  part_number: number;
  url: string;
  start: number;
  end: number; // exclusive
}

export function slices(size: number, partSize: number, parts: UploadPart[]): PartSlice[] {
  return parts.map((p) => {
    const start = (p.part_number - 1) * partSize;
    return { ...p, start, end: Math.min(size, start + partSize) };
  });
}

export interface UploadOptions {
  concurrency?: number;
  retries?: number;
  onProgress?: (uploadedBytes: number) => void;
  put?: (url: string, body: Blob) => Promise<string>; // returns the ETag
}

async function putPart(url: string, body: Blob): Promise<string> {
  const r = await fetch(url, { method: "PUT", body });
  if (!r.ok) throw new Error(`part upload failed: HTTP ${r.status}`);
  const etag = r.headers.get("ETag");
  if (!etag) throw new Error("no ETag in the response: expose it in the bucket CORS settings");
  return etag;
}

export async function uploadParts(
  file: Blob,
  partSize: number,
  parts: UploadPart[],
  opts: UploadOptions = {},
): Promise<{ part_number: number; etag: string }[]> {
  const { concurrency = 4, retries = 3, onProgress, put = putPart } = opts;
  const queue = slices(file.size, partSize, parts);
  const done: { part_number: number; etag: string }[] = [];
  let uploaded = 0;
  async function worker() {
    for (let s = queue.shift(); s; s = queue.shift()) {
      let lastError: unknown;
      for (let attempt = 0; attempt <= retries; attempt++) {
        try {
          const etag = await put(s.url, file.slice(s.start, s.end));
          done.push({ part_number: s.part_number, etag });
          uploaded += s.end - s.start;
          onProgress?.(uploaded);
          lastError = undefined;
          break;
        } catch (e) {
          lastError = e;
        }
      }
      if (lastError) throw lastError;
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, parts.length) }, worker));
  return done.sort((a, b) => a.part_number - b.part_number);
}
