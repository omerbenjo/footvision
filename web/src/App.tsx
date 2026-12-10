import { token } from "./lib/api";
import { go, useRoute } from "./lib/route";
import { Calibrate } from "./screens/Calibrate";
import { LocalMatch } from "./screens/LocalMatch";
import { LocalMatches } from "./screens/LocalMatches";
import { Login } from "./screens/Login";
import { Matches } from "./screens/Matches";
import { Players } from "./screens/Players";
import { Report } from "./screens/Report";
import { Review } from "./screens/Review";
import { Status } from "./screens/Status";
import { Upload } from "./screens/Upload";

function Screen({ route }: { route: string[] }) {
  // Local results (npm run dev only): no API, no sign-in.
  if (route[0] === "local") return route[1] ? <LocalMatch id={route[1]} /> : <LocalMatches />;
  if (!token.get() || route[0] === "login") return <Login />;
  if (route[0] === "new") return <Upload />;
  if (route[0] === "m" && route[1]) {
    const id = route[1];
    switch (route[2]) {
      case "calibrate":
        return <Calibrate id={id} frameIndex={Number(route[3] ?? 0) || 0} />;
      case "players":
        return <Players id={id} />;
      case "review":
        return <Review id={id} />;
      case "report":
        return <Report id={id} />;
      default:
        return <Status id={id} />;
    }
  }
  return <Matches />;
}

export function App() {
  const route = useRoute();
  const wide = route[0] === "local";
  return (
    <>
      <header>
        <a href="#/" className="brand">FootVision</a>
        {token.get() && (
          <button className="link" onClick={() => { token.clear(); go("/login"); }}>יציאה</button>
        )}
      </header>
      <main className={wide ? "wide" : ""}>
        <Screen route={route} />
      </main>
    </>
  );
}
