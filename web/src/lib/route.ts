// Minimal hash router: #/path/segments.
import { useEffect, useState } from "react";

export function parse(hash: string): string[] {
  return hash.replace(/^#\/?/, "").split("/").filter(Boolean);
}

export function go(path: string): void {
  window.location.hash = path.startsWith("#") ? path : `#${path}`;
}

export function useRoute(): string[] {
  const [route, setRoute] = useState(() => parse(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parse(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

/** Where a match in this status should open. */
export function screenFor(id: string, status: string): string {
  switch (status) {
    case "created":
      return `/new`;
    case "uploaded":
      return `/m/${id}/calibrate`;
    case "awaiting_players":
    case "ready":
      return `/m/${id}/players`;
    case "done":
      return `/m/${id}/report`;
    default:
      return `/m/${id}/status`;
  }
}
