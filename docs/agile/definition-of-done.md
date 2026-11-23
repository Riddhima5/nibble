# Definition of Done

A backlog item is **Done** only when all of the following are true.

## Code

- [ ] Every acceptance criterion in the story is met and demonstrated.
- [ ] Code is on `main` through small commits with conventional messages (`feat:`, `fix:`,
      `test:`, `docs:`, `chore:`).
- [ ] No TODOs, commented-out code or stubbed functions. The only exception is behaviour that
      needs trained weights, and that falls back to demo mode.
- [ ] Python passes `ruff check` and `black --check`. TypeScript passes ESLint, Prettier and
      `tsc`.

## Quality

- [ ] New logic has automated tests. Backend coverage stays ≥ 70 % for `app/nutrition` and
      `app/api`.
- [ ] `pytest` and `npm test` pass locally **and** in GitHub Actions, without weights or a
      GPU.
- [ ] The app starts (`uvicorn` + `vite`) and the feature has been tried in the browser at
      phone width and desktop width, in light and dark mode.
- [ ] Errors give a friendly, actionable message, never a stack trace.

## UX and accessibility

- [ ] Inputs are labelled, the feature is keyboard reachable, focus is visible, images have alt
      text, and text and buttons meet AA contrast.

## Documentation

- [ ] The README / API reference / `architecture.md` is updated if behaviour, endpoints or env
      vars changed.
- [ ] Any new estimation assumption is returned in the API `assumptions` and listed in the
      README.
- [ ] The sprint board / burndown is updated.
