# Sprint 3: Compare, history, about, quality and delivery

| | |
| --- | --- |
| **Dates** | Sat 28 Nov – Mon 30 Nov 2026 (3 days) |
| **Sprint goal** | Nibble is demo-ready: the three models can be compared, past results reopened, the project explained, and everything is tested in CI and starts with one command. |
| **Committed** | 25 points |
| **Completed** | _fill in at review_ |

## Selected stories

| ID    | Story                                    | Points |
| ----- | ---------------------------------------- | -----: |
| NB-14 | Compare all three models                 |      5 |
| NB-15 | Model metrics table and chart            |      3 |
| NB-16 | History of recent analyses               |      3 |
| NB-17 | About page                               |      2 |
| NB-18 | Light/dark mode, responsive, accessible  |      3 |
| NB-19 | Continuous integration                   |      3 |
| NB-20 | One-command Docker setup                 |      3 |
| NB-21 | Project documentation                    |      3 |
|       | **Total**                                | **25** |

## Tasks

| Story | Task | Est. (h) | Status |
| --- | --- | ---: | --- |
| NB-14 | Compare page: one upload, three overlay cards with total, ms and items | 2 | Done |
| NB-15 | Metrics table plus accuracy and inference-time bar charts (validated palette), refreshed after each comparison | 1.5 | Done |
| NB-16 | `localStorage` history (20 entries, downscaled photo + pixel-exact mask, quota-safe), reopen via `/?entry=id` | 2 | Done |
| NB-17 | About page with inline SVG diagrams of U-Net, Attention U-Net and DeepLabV3+ | 1.5 | Done |
| NB-18 | Accessibility pass (skip link, focus rings, labels, contrast); code-split routes and charts | 1 | Done |
| — | Distinct hand-picked colours for common classes (found while testing in the browser) | 0.5 | Done |
| NB-19 | GitHub Actions: backend lint + tests + coverage gate, frontend lint + format + types + tests + build, compose check | 1 | Done |
| NB-20 | Backend Dockerfile (CPU torch), frontend multi-stage build + nginx SPA config, `docker-compose.yml` | 1.5 | Done |
| NB-21 | README, `architecture.md`, backlog, sprint plans, retros, DoD, velocity | 2.5 | Done |
| — | Tests: compare page renders three results, history list / reopen / clear | 1 | Done |

## Sprint-specific Definition of Done

- The team-wide [Definition of Done](definition-of-done.md).
- CI is green on `main`.
- `docker compose up --build` serves the app at http://localhost:8080.
- An end-to-end demo script has been rehearsed: analyze → hover legend → compare → history →
  about.

## Burndown

| Day | Date   | Ideal | Actual |
| --- | ------ | ----: | -----: |
| 0   | 28 Nov |    25 |     25 |
| 1   | 28 Nov | 16.7 |        |
| 2   | 29 Nov |  8.3 |        |
| 3   | 30 Nov |     0 |        |

## Review notes

- Demo: _what was shown_
- Stories accepted: _list_
- Carried over: _list, with reason_
