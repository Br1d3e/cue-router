# School deployment with the Pocket 3

Design for `school-deployment` based on `dev` at `f2c01e9`. Use the current planner and executor. This pilot needs no AI changes.

For the **first school release**, leave the Pocket 3 streaming. After the balls stop, tap **RUN**. The phone shows the shot, cue action and simulated replay for that exact layout. Reuse the calibration while the view stays fixed. Ask for a correction only when the observation or shot intent needs one.

## First visit

Bring the phone and the machine that will run CueRouter. Measure the playing area and mark reference positions before moving any balls. Capture one unobstructed view with all six pockets and a known ball near one corner to establish orientation. Capture repeated stationary frames at the reference positions, then a few crowded layouts with rail and pocket shots. Use the exact wireless feed that will serve **RUN**.

The first decision is whether one saved transform and the unshifted ball centers meet the accuracy target. Keep manual review until an independent session confirms it.

## Order of work

| ID | Depends on | What becomes possible | Files in scope, plus relevant checks |
| --- | --- | --- | --- |
| S0 | Current demo | Measure the school setup | School reference captures and evaluation records |
| S1 | S0 | Get a fresh, calibrated layout with **RUN** | `table_vision/camera_stream.py` prototype, `table_vision/vision.py`, `web/app.py` |
| S2 | S1 | Get a verified action and replay with minimal corrections | `web/app.py`, `web/renderer.py` if needed |
| S3 | S2 | Trigger once after motion stops | Camera stream, vision and app |

The first playable pilot ends at S2. Use the first school visit for measurements and a second visit to check whether the calibration survives setup. Run the phone pilot once capture passes. Collect motion clips during that pilot so S3 can be evaluated offline first.

Pilot sizes and thresholds below are proposals. Run each phase's checks in its own worktree against the parent revision. Record the baseline first, then freeze targets before testing on held-out sessions. Review the phone interaction with the player before enabling S1, S2 or S3.

## What already works

- The owner verified Pocket 3 wireless transmission at 1080p60. The local, untracked `table_vision/camera_stream.py` displays an RTSP stream. Frame age, calibration stability and full-layout accuracy at school remain unknown.
- The [phone demo](../web/app.py) supports upload, pocket correction, ball review, mode selection and playback. It constructs a new detector per upload. [TableVision](../table_vision/vision.py) already accepts a homography, reuses it until recalibration and can fit one from five or six resolved pockets. The matrix can remain invertible after the camera moves.
- The web default is one-ply with five options. It searches for a cue action when displaying a plan. [TwoPlySearch](../cue_router/planner/two_ply_search.py) tries executor policies for several options, retains one per option and simulates it. It estimates the next turn without executing a second stroke.

## Capture and review

### What the player sees

| Moment | Planner | Executor |
| --- | --- | --- |
| Set up once | Confirm table orientation and current legal group. Allow an explicit 8-only turn. | Use the same calibrated preview. Choose a ball, pocket, route and position target on the last accepted layout. |
| Tap **RUN** after the balls stop | Freeze a fresh frame. Apply the confirmed legal targets to the detected layout. | Freeze a fresh frame. Revalidate the selection against it. If there is no current selection, collect it on this frame and continue without another capture. |
| Something is uncertain | Highlight the suspect ball or pocket on the frozen frame. Offer correct, recapture or upload. | Keep unaffected choices. Clear the selection if the target disappeared or the layout changed. |
| The search succeeds | Show ball, pocket, route, target region and intended next shot when available. | Show the chosen intent and predicted cue stop. |
| The action is ready | Show aim, speed, tip contact and then the pooltool replay. | Show the same outputs. |

A mode alone cannot specify an executor shot. One tap is realistic for Planner once the group is known, and for Executor once the player has supplied the intent. Keep the [two layout types](adr/0002-split-planner-and-executor-ui-layouts.md). Never assume that an unseen last group ball made the 8 legal. Ask the player if the turn is ambiguous.

### S0. Measure the fixed view

- [ ] **Reference.** Lock the mount, gimbal framing, zoom, orientation, crop and stream resolution. Verify the actual playing dimensions against [ChineseTableSpecs](../cue_router/core/table.py). Use the decoded stream for calibration. Record an asymmetric reference to detect a mirrored or reversed table.
- [ ] **Geometry check.** Place balls on independently measured marks across the center, rails and pocket approaches. Include touching pairs. Use at least 20 positions and repeated stationary frames. Keep reference uncertainty below the error being tested. Save raw detections, transformed centers and corrections separately.
- [ ] **Live check.** Compare a new pocket fit per frame with one fixed fit on the same frames. With each fit compare the current offset with zero. Measure median and 95th-percentile center error in millimetres, repeated-frame spread and signed errors by table zone. Hold out a second setup session. Label missing, extra and misidentified balls separately.
- [ ] **Decision.** Start with fixed calibration if it stays within a proposed 5 mm median and 10 mm p95 on held-out matched balls. Prefer the simplest method meeting both limits. Measure click-to-frame delay with a visible clock or flash, plus upload-to-layout, action and replay times by mode on the school machine. If reference error approaches 5 mm, improve the reference first.

**Why test the offset first?** The photo path subtracts one quarter of the box height along image Y. In a read-only check, a 36 px square centered at (400, 800) became (400, 791). With an ideal overhead scale of 57.15 mm per 36 px, that moves the estimate 14.29 mm. Zero offset preserved the center. Separately, the default boundary correction moved a ball at 28.575 mm from a cushion to 33.575 mm. These synthetic checks isolate the math. They do not measure Pocket 3 accuracy.

If errors grow radially, compare lens correction and a calibration at ball-center height against the pocket-plane fit. If only frame-to-frame scatter is high, compare a single frame with the median center across a short stationary burst. If identities fail, collect those crops before retraining. A stable wrong center survives averaging.

### S1. Capture a fresh layout

- [ ] **Change.** Keep one reader draining the feed and reuse the loaded detector. On setup, load the saved calibration for this view or fit one from five or six pockets. Confirm the overlay and save the validated transform. On **RUN**, take the next fresh frame, freeze its image and record its sequence, time and calibration version. Discard queued old frames. A recent decode time alone cannot exclude transport lag.
- [ ] **Unit check.** Reject a frozen feed, out-of-order frame, changed dimensions or stale calibration. Verify orientation and compare visible fixed landmarks with their saved positions. Set the drift limit using S0 jitter and the error budget. If landmarks are obscured, wait or recapture. If drift persists, refit and confirm orientation. Preserve upload as a fallback.
- [ ] **Live check.** Run 30 captures, including a reconnect, a moved mount and an occluded pocket. Require zero stale or misoriented layouts accepted. Verify that a clean view recovers without relabeling every turn.
- [ ] **Timing.** Against S0, target p95 scene age below 500 ms and p95 **RUN** to layout under 2 s. Report delays and failed captures separately. Keep manual review on for this phase.

### S2. Finish a turn on the phone

- [ ] **Change.** Reuse the review editor for unresolved identities, missing cue ball, implausible disappearances, overlaps and large corrections. Use the S0 error budget to flag corrections. Keep **Edit** available even on a clean frame. Separate time spent correcting vision from time spent choosing a shot.
- [ ] **Unit check.** Bind action, diagram and replay to the same capture, corrected layout, mode and intent. A new run or edit supersedes older work. Test delayed rendering, double taps and a failed search. Try the next planner option if the first has no valid action. In Executor, report failure for the chosen intent. Never replay a stale result.
- [ ] **Live check.** Audit 50 consecutive stationary turns across two sessions, including both modes. Target at least 45 without a vision edit or retake and zero silently accepted wrong identities, missing balls or extra balls. Count rejected frames in the denominator. Audit against independent labels, including accepted frames.
- [ ] **Timing.** Show the action as soon as it passes first-contact, called-pocket and scratch checks. Render the same simulation afterward. Measure p50 and p95 by mode. Target at most 2 s of added p95 delay over S0's same-layout search and render times, excluding human selection. Record absolute wait and correction seconds per turn too.

### S3. Trigger once when play stops

- [ ] **Change.** Start in observation-only mode. Arm after sustained ball movement. Wait through slow rolls and brief pauses. Require a clear view and stable matched centers for a dwell time measured in seconds. A hand, cue, shadow, dropped frame or frozen stream cannot establish stillness. Tune thresholds on recordings using S0 jitter.
- [ ] **Unit check.** Emit one event for a changed settled layout. Rearm only after new motion. Renewed motion invalidates a pending result. Test stationary idle, a slow rail roll, occlusion, a scratch and a reconnect. Keep manual **RUN** available.
- [ ] **Live check.** Compare proposed events with human-marked stops over 100 held-out shots. Require at least 95 correctly detected stops, zero premature or duplicate searches and no triggers in a separate 10-minute idle clip. Target p95 stop-to-event within 2 s. If these checks fail, retain manual capture.
- [ ] **Enablement.** After player review, send accepted events through S2. Run Planner only with valid turn context. In Executor, prepare the fresh layout and wait for missing intent. Never carry a previous shot's target into a new turn automatically.


## Pilot decision

For an unexpected recommendation, replay the same turn with independently measured centers and detected centers while holding the search settings and seed fixed. Record whether the choice changed. Track errors in layout and shot selection separately. Keep automatic triggering off until the S3 observation run passes.
