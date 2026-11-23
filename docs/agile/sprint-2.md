# Sprint 2: Frontend analyze flow and demo mode

| | |
| --- | --- |
| **Dates** | Thu 26 Nov – Fri 27 Nov 2026 (2 days) |
| **Sprint goal** | From a phone or a laptop, a user can pick or take a photo, analyse it and understand the result (overlay, items, total, assumptions). Demo mode is clearly flagged. |
| **Committed** | 27 points |
| **Completed** | _fill in at review_ |

## Selected stories

| ID    | Story                                    | Points |
| ----- | ---------------------------------------- | -----: |
| NB-07 | Upload a photo (drag and drop / picker)  |      3 |
| NB-08 | Mobile camera capture                    |      2 |
| NB-09 | Choose model and plate size              |      2 |
| NB-10 | Segmentation overlay with highlighting   |      8 |
| NB-11 | Calorie total, table and donut chart     |      5 |
| NB-12 | "How we estimated this" assumptions      |      2 |
| NB-13 | Demo mode without trained weights        |      5 |
|       | **Total**                                | **27** |

## Tasks

| Story | Task | Est. (h) | Status |
| --- | --- | ---: | --- |
| — | Scaffold React + Vite + TS + Tailwind v4, React Router, ESLint/Prettier, Vitest + RTL | 1.5 | Done |
| — | Branding: bitten-cookie SVG logo, favicon, saffron palette, layout, light/dark toggle | 1.5 | Done |
| — | Typed API client (`VITE_API_URL`) with friendly error mapping | 1 | Done |
| NB-07 | Drag and drop + picker with client-side validation and preview | 1.5 | Done |
| NB-08 | `capture="environment"` camera input, mobile bottom nav | 0.5 | Done |
| NB-09 | Model radio cards (DeepLabV3+ default), "Advanced" plate diameter | 1 | Done |
| NB-10 | `<canvas>` compositor: live opacity, highlight-one-class and dim the rest | 2.5 | Done |
| NB-10 | Legend chips, table rows and donut slices drive the highlight | 1 | Done |
| NB-11 | Total card, items table, Recharts donut (class colours, tooltip, screen-reader summary) | 2 | Done |
| NB-11 | "No food spotted" empty state | 0.5 | Done |
| NB-12 | Collapsible assumptions with the formula | 0.5 | Done |
| NB-13 | Global demo / server-down notice from `/api/health`, per-result demo banner | 1 | Done |
| — | Tests: upload component, results table from a mocked response, analyze happy and error paths | 2 | Done |

## Sprint-specific Definition of Done

- The team-wide [Definition of Done](definition-of-done.md).
- Tried at 390 px (dark) and 1280 px (light) against the real backend, with no console errors.
- "Taking a bite…" loading state, and friendly messages for a bad file, a server outage and
  no food detected.

## Burndown

| Day | Date   | Ideal | Actual |
| --- | ------ | ----: | -----: |
| 0   | 26 Nov |    27 |     27 |
| 1   | 26 Nov |  13.5 |        |
| 2   | 27 Nov |     0 |        |

## Review notes

- Demo: _what was shown_
- Stories accepted: _list_
- Carried over: _list, with reason_
