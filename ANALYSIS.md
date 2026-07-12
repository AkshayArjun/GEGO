# GEGO planner/behaviour analysis — 2026-07-13

Why the robot "doesn't use its multimodal input well", drives into obstacles, misses
objects in search mode, loops for help at the goal, and why the knowledge-base/memory
layer didn't seem to help. Verdict up front: **most of these are bugs and design gaps in
the scaffolding around the model, not model stupidity** — plus one place where a 4B VLM
genuinely is the limit (object localization), which must be solved deterministically.

---

## 1. "Takes a trajectory toward obstacles and gets stuck there"

### Bug A — direction goals wrongly disable obstacle avoidance near the goal ⛔→✅ FIXED
`_plan_to_goal` published a `/gego/target` region (r=0.3) for **every** goal, including
pure direction goals ("head front-left"). The STT node excludes all obstacle balls within
`0.3 + ball radius ≈ 0.40 m` of the target from the unsafe set (that exclusion exists so
the robot can approach a goal *object*). A direction goal is placed at
`sector_clear − 0.35 m`, and the sector minimum is over a 45° wedge — so the goal point
can legitimately land within 0.40 m of wall/cube surface points elsewhere in the wedge.
Those exact obstacle balls got dropped → no repulsion → robot noses into the obstacle →
physically stuck → STUCK/replan loop.
**Fix:** only a goal resolved from a *known object* gets a target region; direction goals
publish an empty target (full avoidance stays live).

### Bug B — goals placed 2 m into unseen space, never re-validated ⏳ P1
When a sector reads `clear`, `goal_from_direction` places the goal `default_reach=2.0 m`
out. "Clear" only means "nothing seen *yet*" (STT obstacle ROI is 2.0 m). As the robot
approaches, the obstacle appears; if the goal is at/behind it there is no feasible tube
(paper Assumption 3) → stall → STUCK → replan from the same info → similar goal → loop.
**Planned fix (P1):** goal supervisor — periodically re-ground the active goal against
fresh lidar; if it is now within `stop_margin` of a sensed obstacle, retract it along its
bearing (or declare arrival).

### Design gap — no camera-bearing ↔ direction fusion ⏳ P1/P2
Camera FOV ≈ 60°: everything visible is between front-left and front-right, yet Gemma
picks from 8 directions and was observed choosing by *openness*, not by where the target
is. Nothing maps "object in left half of frame" → bearing. A 4B can't be prompted into
metric spatial reasoning; the fix is deterministic (see §5). A cheap prompt rule was
added meanwhile: *anything you can see is front-left/front/front-right — pick by which
half of the image it is in.*

## 2. Search mode misses an object that's right in the frame

Root causes in `_search_step_worker` / `_scan_tick`:
1. **Gate bug** ✅ FIXED: a find was only accepted when `intent == 'PLAN'` **and**
   `goal_direction`/waypoints were present. gemma3:4b often answers CHAT ("Yes, I can see
   the ball!") or PLAN-without-direction → fell through to "keep rotating". The normal
   plan path has a direction fallback; the search path didn't.
   **Fix:** accept `intent==PLAN` *or* any goal field as "found"; if direction missing,
   parse it from the speech, else default `front` (it can see it, so it's ahead).
2. **Stale frame race** ✅ FIXED: `SCAN_STEP` fires in the same control tick the rotation
   stops; the orchestrator immediately used an image captured mid-rotation.
   **Fix:** settle 0.4 s, then wait (≤2 s) for a frame newer than the stop.
3. **Zero view overlap** ✅ FIXED: 60° scan step ≈ 60° camera FOV; objects on the seam
   are half-visible in both frames. **Fix:** default `scan_step_deg` 60→45.
4. **One-shot "detect AND plan" query** ✅ IMPROVED: search query rewritten to a simpler
   contract — reply PLAN with a front-cone direction if visible, else SEARCH.

## 3. Reaches the goal, then "gets stuck" and keeps asking for help

1. **Tolerance mismatch** ✅ FIXED: the goal is deliberately placed 0.35 m short of
   whatever is in that direction, but REACHED required getting within `reach_tol=0.15 m`.
   Residual repulsion from balls just outside the exclusion ring parks the robot at
   ~0.2–0.4 m → never REACHED → motion-based StuckMonitor fires **at the goal** →
   replan of the same command → loop → "help me".
   **Fix:** separate `goal_tol=0.35` for the final waypoint (0.15 stays for intermediate
   ones), and STUCK with the final goal closer than `stuck_near_goal=0.6 m` now reports
   REACHED (close enough) instead of STUCK.
2. **No replan cap** ✅ FIXED: STUCK→replan was unconditional; same command + same world
   = same plan, forever. **Fix:** `max_replans=2` per command, then the orchestrator asks
   the operator a concrete question instead.
3. **No loop closure** ✅ PARTLY FIXED: on REACHED the STT node kept the stale
   `target_region` and the model was never told anything (REACHED/STUCK never entered
   memory — Gemma had no record the task ended). **Fix:** target cleared on REACHED/HALT;
   `[event] goal reached` / `stuck` tags appended to conversation memory.
   Full fix is the P1 TASK STATE block (below).

## 4. Why knowledge base + memory "didn't work"

Mechanically both work (bible loads & ships each call; memory rolls). They didn't *help*
because:
- **The prompt contradicted itself** ✅ FIXED: SYSTEM_PROMPT said *"Do NOT output
  coordinates or trajectory_waypoints"* (PLAN section) **and**, four lines later, kept a
  pre-world-model paragraph: *"Keep waypoints sparse (3-4). trajectory_waypoints MUST be
  REAL numbers…"*. `strategies.md` also still said "plan a route (3–4 waypoints)". A 4B
  given two contradictory contracts follows either at random. All waypoint-era text
  removed; Modelfile regenerated.
- **Memory stores dialogue, not state** ⏳ P1: small models can't infer task state from
  chat history. Needed: a deterministic TASK STATE block in every user message
  (`CURRENT TASK | STATUS | replans | LAST EVENT`), written by code on every
  plan/REACHED/STUCK, not left for the model to notice.
- **Context bloat** ⏳ P2: system prompt (~4 k chars) + bible (~5 k) partially duplicate
  each other; long partially-irrelevant context degrades small models (lost-in-the-
  middle) and costs CPU prompt-processing time every call. Halve + dedupe the bible.
- REMEMBER is model-initiated and rarely fires on a 4B ⏳ P2: key events (object seen at
  X, goal reached at Y) should be written to session memory deterministically.

## 5. Where the model genuinely is the limit — and the complete fix (P1/P2)

**Object localization must be deterministic.** `WorldModel.note_object` is never called,
so `object_position()` is always None and `target_label` does nothing. Pipeline to build
(RGB-only waffle — no depth cam):
1. **Detect** the object per frame — for the demo worlds (coloured primitives) a classical
   OpenCV HSV+contour detector is enough; no new model.
2. **Bearing** from pixel column (linear map across ~60° FOV).
3. **Range** = lidar ray at that bearing.
4. `world.note_object(label, x, y)` → "go to the cone" becomes a lookup; Gemma only picks
   *which* label; SEARCH's found-check becomes detector-driven (fixes §2 at the root).

Model note: gemma3:4b stays fine as the conversational brain once geometry is fully out
of its hands. Worth a side-by-side trial: **qwen2.5vl:3b** (~3 GB, fits the 4 GB card)
does native visual grounding (bounding boxes) → gives steps 1–2 for *arbitrary* objects.

## Fix plan / status

| # | Fix | Status |
|---|-----|--------|
| P0.1 | Remove contradictory waypoint text from SYSTEM_PROMPT + strategies.md; regen Modelfile; add camera-FOV direction rule | ✅ done 2026-07-13 |
| P0.2 | No target-region exclusion for direction goals | ✅ done |
| P0.3 | `goal_tol=0.35` final-waypoint tolerance; STUCK near goal ⇒ REACHED; clear target on REACHED/HALT | ✅ done |
| P0.4 | Replan cap (2) ⇒ ASK operator; REACHED/STUCK events into memory | ✅ done |
| P0.5 | Search: relaxed found-gate + direction fallback; fresh-frame wait; 45° steps; simpler query | ✅ done |
| P1.1 | TASK STATE block in every prompt (deterministic task memory) | ☐ |
| P1.2 | Goal supervisor: retract goals contradicted by new lidar | ☐ |
| P2.1 | OpenCV detector → bearing + lidar range → `note_object` (object localization) | ☐ |
| P2.2 | Trim/dedupe knowledge bible; deterministic session-memory events | ☐ |
| P2.3 | Trial qwen2.5vl:3b vs gemma3:4b; JSON-schema structured output | ☐ |
