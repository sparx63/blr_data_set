import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { getApiBase } from "../api/client";
import { useWake } from "../context/WakeContext";

const NAV = [
  { to: "/", label: "Overview" },
  { to: "/recognition", label: "Identifications" },
  { to: "/acoustic", label: "Sounds" },
  { to: "/cameras", label: "Camera photos" },
  { to: "/discovery", label: "Discovery" },
  { to: "/registry", label: "Potential discoveries" },
  { to: "/adaptation", label: "Adaptation" },
  { to: "/wildlife", label: "Real wildlife test" },
  { to: "/ecology", label: "Places" },
  { to: "/queue", label: "What to check" },
  { to: "/reviews", label: "Reviews" },
  { to: "/report", label: "Report" },
  { to: "/adaption", label: "Tool usage" },
  { to: "/ghost", label: "Hidden declines" },
  { to: "/ghost/audit", label: "Data check" },
  { to: "/ghost/validation", label: "Validation" },
  { to: "/ghost/trends", label: "Trends" },
  { to: "/ghost/sites", label: "Sites" },
  { to: "/ghost/plan", label: "Where to check next" },
];

export function Layout() {
  const wake = useWake();
  const [open, setOpen] = useState(false);

  if (wake.phase === "waking") {
    return (
      <main className="mx-auto flex min-h-screen max-w-xl flex-col justify-center px-6">
        <p className="text-sm uppercase tracking-wide text-forest">Beyond the Canopy</p>
        <h1 className="mt-3 font-display text-4xl">Starting the server</h1>
        <p className="mt-4 text-lg leading-relaxed text-muted">
          The free server may have been asleep. This can take about a minute. Please wait.
        </p>
        <p className="mt-4 text-sm text-muted">Trying {getApiBase()}/api/health · {Math.round(wake.elapsedMs / 1000)}s</p>
      </main>
    );
  }

  if (wake.phase === "error") {
    return (
      <main className="mx-auto flex min-h-screen max-w-xl flex-col justify-center px-6">
        <h1 className="font-display text-4xl">The server did not start</h1>
        <p className="mt-4 text-lg text-muted">{wake.error.message}</p>
        <p className="mt-3 text-sm">
          URL: {wake.error.url}
          <br />
          Status: {wake.error.status === null ? "no response" : wake.error.status}
        </p>
        <button type="button" className="mt-6 w-fit rounded-md bg-forest px-4 py-2 text-white" onClick={() => window.location.reload()}>
          Try again
        </button>
      </main>
    );
  }

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[240px_1fr]">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="border-b border-line bg-white px-4 py-3 lg:hidden">
        <div className="flex items-center justify-between">
          <p className="font-display text-xl">Beyond the Canopy</p>
          <button
            type="button"
            className="rounded-md border border-line px-3 py-1.5 text-sm"
            aria-expanded={open}
            aria-controls="site-nav"
            onClick={() => setOpen((v) => !v)}
          >
            Menu
          </button>
        </div>
      </header>
      <nav
        id="site-nav"
        className={`${open ? "block" : "hidden"} border-b border-line bg-white px-4 py-4 lg:block lg:border-b-0 lg:border-r lg:px-5 lg:py-8`}
        aria-label="Main"
      >
        <p className="hidden font-display text-2xl lg:block">Beyond the Canopy</p>
        <p className="mt-1 hidden text-sm text-muted lg:block">A plain guide to Nilgiris wildlife recordings.</p>
        <ul className="mt-4 space-y-1 lg:mt-8">
          {NAV.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end={item.to === "/" || item.to === "/ghost"}
                onClick={() => setOpen(false)}
                className={({ isActive }) =>
                  `block rounded-md px-3 py-2 text-sm ${isActive ? "bg-forest text-white" : "text-ink hover:bg-paper"}`
                }
              >
                {item.label}
              </NavLink>
            </li>
          ))}
        </ul>
        <p className="mt-6 text-xs text-muted">
          Server {wake.health.status === "ok" ? "ready" : "degraded"} · {wake.health.record_count} recordings
        </p>
      </nav>
      <main id="main" className="px-4 py-8 sm:px-8 lg:px-10">
        <Outlet />
      </main>
    </div>
  );
}
