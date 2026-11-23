import { Suspense } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { useTheme } from "../hooks/useTheme";
import { ServerNotice } from "./DemoBanner";
import { Logo } from "./Logo";
import { Spinner } from "./Spinner";

const NAV = [
  { to: "/", label: "Analyze", icon: "🍽️" },
  { to: "/compare", label: "Compare", icon: "⚖️" },
  { to: "/history", label: "History", icon: "🕘" },
  { to: "/about", label: "About", icon: "ℹ️" },
];

function navClass({ isActive }: { isActive: boolean }) {
  return `rounded-full px-3 py-2 text-sm font-medium transition ${
    isActive
      ? "bg-saffron-100 text-saffron-900 dark:bg-saffron-900/50 dark:text-saffron-100"
      : "text-stone-700 hover:bg-stone-100 dark:text-stone-300 dark:hover:bg-stone-800"
  }`;
}

function mobileNavClass({ isActive }: { isActive: boolean }) {
  return `flex flex-1 flex-col items-center gap-0.5 py-2 text-xs font-medium ${
    isActive ? "text-saffron-700 dark:text-saffron-300" : "text-stone-600 dark:text-stone-400"
  }`;
}

export function Layout() {
  const { theme, toggle } = useTheme();
  return (
    <div className="flex min-h-dvh flex-col">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-full focus:bg-white focus:px-4 focus:py-2 focus:shadow dark:focus:bg-stone-900"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-30 border-b border-stone-200/80 bg-stone-50/85 backdrop-blur dark:border-stone-800 dark:bg-stone-950/85">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3">
          <NavLink to="/" aria-label="Nibble home">
            <Logo size={34} />
          </NavLink>
          <nav aria-label="Main" className="hidden items-center gap-1 sm:flex">
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} end={n.to === "/"} className={navClass}>
                {n.label}
              </NavLink>
            ))}
          </nav>
          <button
            type="button"
            onClick={toggle}
            className="btn-secondary h-10 w-10 !p-0"
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            title={theme === "dark" ? "Light mode" : "Dark mode"}
          >
            <span aria-hidden="true">{theme === "dark" ? "☀️" : "🌙"}</span>
          </button>
        </div>
      </header>

      <main id="main" className="mx-auto w-full max-w-6xl flex-1 px-4 pb-28 pt-6 sm:pb-12">
        <div className="mb-6 empty:hidden">
          <ServerNotice />
        </div>
        <Suspense
          fallback={
            <div
              className="flex justify-center py-20 text-saffron-700 dark:text-saffron-300"
              role="status"
            >
              <Spinner className="h-8 w-8" />
              <span className="sr-only">Loading…</span>
            </div>
          }
        >
          <Outlet />
        </Suspense>
      </main>

      <footer className="hidden border-t border-stone-200 py-6 text-center text-sm sm:block dark:border-stone-800">
        <p className="muted">
          Nibble · CSET 455 Agile Software Development Lab, Bennett University
        </p>
      </footer>

      {/* Thumb-friendly bottom navigation on phones */}
      <nav
        aria-label="Main"
        className="fixed inset-x-0 bottom-0 z-30 flex border-t border-stone-200 bg-white/95 pb-[env(safe-area-inset-bottom)] backdrop-blur sm:hidden dark:border-stone-800 dark:bg-stone-900/95"
      >
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} end={n.to === "/"} className={mobileNavClass}>
            <span aria-hidden="true" className="text-lg">
              {n.icon}
            </span>
            {n.label}
          </NavLink>
        ))}
      </nav>
    </div>
  );
}
