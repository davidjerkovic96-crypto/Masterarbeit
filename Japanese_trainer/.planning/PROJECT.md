# Japanese Trainer

## What This Is

A personal, lightweight responsive web app for daily Japanese study. It teaches beginner-to-intermediate Japanese through vocabulary drills, grammar exercises, and progress tracking — built specifically for a 6-month sprint toward conversational ability before a Japan trip.

## Core Value

Daily consistent practice with visible progress — the app must make it easy to open, do something useful, and see yourself improving.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Daily vocabulary flashcards from a mix of JLPT N5/N4 and travel/daily-life word lists
- [ ] Grammar drills covering: particles (wa, ga, wo, ni...), verb conjugations, polite vs casual speech (desu/masu vs plain form), and common sentence patterns
- [ ] Progress dashboard with streak counter, daily stats, and per-skill breakdown (vocab / grammar)
- [ ] Spaced repetition logic for vocabulary — prioritize words due for review
- [ ] Mobile-friendly responsive design — usable on phone without pinching/zooming
- [ ] All data stored locally (localStorage/IndexedDB) — no backend, no login, no server required
- [ ] Flexible session format — no forced timers or daily minimums, open-ended usage

### Out of Scope

- Claude/AI conversation practice — deferred to v2; API cost model unclear, subscription ≠ API access
- Multi-user or cloud sync — personal use only, no account system needed
- Kanji writing/stroke order — too deep for A1-A2 focus; adds scope without trip-relevant payoff
- Audio/pronunciation — good to have but not core to v1; can add later
- Backend server — local-only keeps it lightweight and zero-maintenance

## Context

- **User level**: ~A1-A2 after 6 months of casual study
- **Goal**: Conversational Japanese for real interactions during a Japan trip in ~6 months
- **Usage style**: Flexible, open-ended sessions — not a rigid daily curriculum
- **Deployment**: Personal machine + phone browser (no hosting required, just open the HTML/JS app)
- **Focus conversations for Japan**: ordering food, transport, shopping, directions, casual small talk, polite greetings
- **Grammar priority order**: particles → polite/casual distinction → verb conjugations → sentence patterns

## Constraints

- **Stack**: No backend — browser-only SPA (React/Vite or vanilla JS); data in localStorage/IndexedDB
- **Timeline**: 6 months to Japan trip — v1 must ship quickly so study time actually happens
- **Scope**: Personal use only — no auth, no multi-tenancy, no API costs
- **Maintenance**: Zero-maintenance target — no server to keep running

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Browser-only, no backend | Personal use + lightweight constraint; localStorage sufficient for one user's progress | — Pending |
| Skip conversation bot for v1 | API cost concern; Claude.ai subscription ≠ API access; core vocab/grammar value more immediate | — Pending |
| JLPT N5/N4 + travel vocab mix | Pure JLPT is exam-focused; pure travel misses grammar foundations; mix covers both angles | — Pending |
| All grammar areas in scope | User confirmed all four areas (particles, conjugations, polite/casual, sentence patterns) matter for trip | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd:transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-03-28 after initialization*
