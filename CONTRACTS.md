# Contracts — L0 Draft Engine (coordinator + engine)

User-facing rules this repo guarantees. Every rule names the tests that guard it; those tests are named `contract <ID>: …` (pytest functions `test_contract_C_<AREA>_<n>_…` whose docstring starts `contract C-<AREA>-<n>: …`) and fail if the rule breaks.
Changing, weakening or deleting a rule or its contract tests needs the user's explicit approval in the conversation (see AGENTS.md).

## C-LANES-1 — A draft re-send is matched to timing by lane
When Gold re-sends Original audio for a draft, each timed lane's audio is drafted in the timing's lane order whatever field numbering or extra lanes the client sends now, and this holds when a different volunteer than the one that timed the task (with a different cache) takes the draft.
Why: 21cef1d — exact lane/field equality refused every draft whose captured lanes differed from timing time (render-only lease failures across two workers).
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_LANES_1_two_workers_with_different_caches_render_the_resend_on_the_timing_lanes`
- `tests/test_e2e_swarm.py` — `test_contract_C_LANES_1_draft_resend_with_a_lane_the_timing_lacked_drafts_the_timed_lane_with_its_own_audio`
- `tests/test_e2e_swarm.py` — `test_contract_C_LANES_1_draft_resend_in_another_field_order_is_leased_in_the_timing_order`

## C-LANES-2 — A re-send missing a timed speaker gets an actionable 409
A draft re-send lacking a timed lane is refused with typed 409 `original-audio-lane-missing` telling the annotator to play the task audio so every timed speaker is captured.
Why: 21cef1d — replaced the opaque "Original audio lanes differ" refusal.
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_LANES_2_draft_resend_missing_a_timed_lane_is_refused_with_a_typed_conflict`

## C-LANES-3 — Owners re-time changed Original input
Uploading different Original audio for an already-timed task re-times it and replaces that owner's cached timing (no 409); other owners' timings are untouched.
Why: 21cef1d — a lane captured after timing pinned the stale timing forever.
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_LANES_3_owner_retimes_changed_original_input_replacing_the_cached_timing`

## C-SWARM-1 — Swarm drafting is LLM-only
Swarm drafts come only from workers with a proved LLM text decoder; requests without the LLM opt-in, non-LLM workers, and results without LLM text of the timed audio are refused with typed errors.
Why: 9fde2cf — swarm drafting made LLM-only.
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_SWARM_1_draft_request_without_llm_opt_in_is_refused_with_a_typed_error`
- `tests/test_e2e_swarm.py` — `test_contract_C_SWARM_1_timing_only_worker_times_but_drafting_gets_typed_no_capacity`
- `tests/test_e2e_swarm.py` — `test_contract_C_SWARM_1_drafts_without_llm_text_of_the_timed_audio_are_rejected`

## C-V4G-1 — v4g donors keep timing for v4g clients
Volunteers on the v4g release keep timing tasks for v4g clients, never draft, and v4g and current-release work never cross.
Why: 9fde2cf — v4g donors kept serving older clients after the LLM-only switch.
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_V4G_1_v4g_donor_times_for_v4g_clients_only_and_never_drafts`
- `tests/test_e2e_swarm.py` — `test_contract_C_V4G_1_v4g_and_current_release_work_never_cross`

## C-RELEASE-1 — Stale timing is recomputed, not served
Timing cached under an older release, or that the enforced release would reject, is recomputed with the current model instead of being returned.
Why: 2f38c13, 9fde2cf — cached timings outlived the release that must produce them.
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_RELEASE_1_timing_cached_under_an_older_release_is_retimed_with_the_current_model`
- `tests/test_coordinator.py` — `test_contract_C_RELEASE_1_timing_cached_without_release_enforcement_is_recomputed_once_enforced`

## C-WORKERS-1 — Worker registrations are capped
The coordinator accepts at most `COORDINATOR_MAX_WORKERS` (default 256) registered workers, pruning idle workers first.
Why: a49f6e8 — unbounded registrations.
Guarded by:
- `tests/test_coordinator_enhancement.py` — `test_contract_C_WORKERS_1_worker_registry_is_bounded_and_prunes_idle_workers_first`

## C-ASR-1 — ASR word ends are clamped to the segment
A recognised word ending at (or a float hair past) its segment's end is kept with its end clamped to the segment, never dropped.
Why: ee58d8d, 4fb89e2 — words on GigaAM's final frame vanished from drafts.
Guarded by:
- `tests/test_engine.py` — `test_contract_C_ASR_1_word_ending_on_final_gigaam_frame_is_kept_despite_float_error`

## C-HTTP-1 — Oversized JSON bodies answer 413
JSON bodies over their limit answer 413 (not a 400 parse error), and public `/v1/draft` and `/v1/timing/lookup` bodies are bounded by the JSON limit.
Why: 0472dcc, d209ac9.
Guarded by:
- `tests/test_coordinator.py` — `test_contract_C_HTTP_1_oversized_worker_json_answers_413_not_a_parse_error`
- `tests/test_coordinator.py` — `test_contract_C_HTTP_1_public_task_json_bodies_use_the_json_limit_not_the_upload_limit`

## C-HTTP-2 — Draft options that don't match the timing answer 422
`/v1/draft` options inconsistent with the timing (unknown preserved lane, duplicate timing lane) answer 422, not 500.
Why: ea33b52.
Guarded by:
- `tests/test_app.py` — `test_contract_C_HTTP_2_draft_rejects_options_that_do_not_match_the_timing`

## C-BUSY-1 — Capacity exhaustion answers 503, not a hang or crash
A duplicate upload outliving its wait on the first flight, or a timing larger than the cache, answers 503.
Why: fb9906f, 0357b02.
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_BUSY_1_duplicate_upload_outliving_its_wait_answers_503`
- `tests/test_e2e_swarm.py` — `test_contract_C_BUSY_1_timing_beyond_cache_capacity_answers_503`

## C-JOB-1 — Volunteers can only complete their own job
A worker cannot complete another task's or another model's job; such results are refused and never reach the owner.
Why: swarm result integrity (owner isolation).
Guarded by:
- `tests/test_e2e_swarm.py` — `test_contract_C_JOB_1_worker_cannot_complete_another_task_or_model`

## C-RPC-1 — Unusable inference RPC timeouts are rejected up front
An unusable `BABEL_INFERENCE_RPC_SECONDS` (nan, inf, huge, ≤0, non-numeric) is rejected before any request is sent, so the backend is neither hung nor killed.
Why: 93e2279.
Guarded by:
- `tests/test_browser_engine.py` — `test_contract_C_RPC_1_rpc_rejects_unusable_timeout_before_sending`

## C-ENHANCE-1 — Compatible clients use the prepared backend model
Remote enhancement accepts a different client implementation fingerprint when model ID and source graph match. Results must identify the backend's own prepared implementation; source identity, track order, WAV digests and clocks remain validated.
Why: Store Gold 0.4.6 was rejected with HTTP 422 by healthy older official backends solely because its build fingerprint differed.
Guarded by:
- `tests/test_browser_engine.py` — `test_contract_C_ENHANCE_1_client_build_fingerprint_does_not_reject_the_same_model`
- `tests/test_browser_engine.py` — `test_contract_C_ENHANCE_1_wrong_backend_result_build_is_still_rejected`
- `tests/test_browser_engine.py` — `test_contract_C_ENHANCE_1_changed_source_graph_is_rejected_before_inference`

## C-ENHANCE-2 — An engine proves and serves denoising without its speech model
The official engine proves ZipEnhancer at startup by enhancing two generated lanes through the same path requests take, and advertises the build that did it; it then serves 1–8 lanes. A runtime packaged for another speech model than this release answers timing and drafting with 503 without reaching the worker, so those requests cannot take healthy denoising down.
Why: 2026-11-20 — the current Gold runtime cannot pass the legacy speech preflight, so no engine newer than the pair-only ones could start; they answered 422 to every 1- and 3+-speaker denoise request.
Guarded by:
- `tests/test_browser_engine.py` — `test_contract_C_ENHANCE_2_prepare_advertises_the_build_that_enhanced_its_generated_lanes`
- `tests/test_browser_engine.py` — `test_contract_C_ENHANCE_2_runtime_of_another_speech_model_refuses_timing_and_drafting_without_reaching_the_worker`

## C-VOLUNTEER-1 — A failing volunteer does not fail a denoise request another volunteer can complete
When a volunteer reports an error or uploads a result that does not match the request, the denoise request moves to another volunteer that is at hand (busy with other work, or polled within ten seconds), at most three volunteers per request; the volunteer that failed is not offered that request again, its lost lease cannot complete it, and any download or upload it still has open is cut so the next volunteer gets the audio at once. Past `COORDINATOR_QUEUE_SECONDS`, a queued denoise request keeps waiting up to `COORDINATOR_ENHANCE_QUEUE_SECONDS` (default 60) for as long as such a volunteer is at hand; the longer wait never shortens the ordinary one. With no other volunteer at hand the owner gets 503 at once, as before.
Why: 2026-11-20 — one volunteer failed all 15 denoise jobs it leased in three days; every one became a 503 for the owner while a working volunteer was seconds away.
Guarded by:
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_1_failed_volunteer_hands_the_denoise_job_to_another_volunteer`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_1_a_denoise_request_tries_three_volunteers_and_blames_none_when_all_fail`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_1_denoise_job_waits_past_the_queue_limit_for_a_busy_volunteer`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_1_extended_wait_ends_once_no_volunteer_is_at_hand`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_1_denoise_wait_never_shortens_the_queue_limit`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_1_failed_volunteers_unfinished_download_does_not_hold_the_audio`

## C-VOLUNTEER-2 — A silent volunteer loses its denoise lease
A denoise lease with no volunteer request and no moving audio transfer for `COORDINATOR_LEASE_SILENCE_SECONDS` (default 60) goes back to the queue under C-VOLUNTEER-1; a stalled download or upload is cut, and nothing the cut volunteer still sends can complete or fail the next lease. Progress reports, audio downloads and result uploads that keep moving are contact.
Why: 2026-11-20 — a volunteer that vanished mid-job held the lease for the full 480 s; the owner waited 8 minutes for a 503. Across 1,052 completed volunteer jobs the longest silence of a working volunteer was 28 s.
Guarded by:
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_2_silent_volunteer_loses_the_lease_to_another_volunteer`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_2_volunteer_that_keeps_reporting_keeps_the_lease`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_2_transfers_that_keep_moving_outlast_the_silence_limit`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_2_stalled_upload_is_cut_and_cannot_fail_the_next_volunteer`

## C-VOLUNTEER-3 — Repeat offenders stop getting denoise jobs
A volunteer that fails two denoise jobs in a row which another volunteer then completes gets no denoise leases for `COORDINATOR_BAN_SECONDS` (default 1800), doubled on each repeat up to 24 hours. "In a row" is the volunteer's own order: a failure from before its last completed job does not count, and one job counts once. The record follows the public address the proxy reports, across re-registration; only where the coordinator sees no public address does it follow the client instance, else the registration. A client id is never trusted from elsewhere: every volunteer sees the ids of the owners it works for. One completed denoise job clears the record. A job no volunteer completes blames nobody, so a recording that fails everywhere cannot ban the swarm. Records are in memory: they end with the coordinator process, and one untouched for 24 hours after its ban ended is forgotten.
Why: 2026-11-20 — the same failing volunteer was handed every denoise job the working one was too busy to take.
Guarded by:
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_3_two_failures_others_complete_ban_the_client_from_denoising`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_3_failure_before_the_volunteers_own_completed_job_does_not_count`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_3_record_follows_the_public_address_not_a_claimed_client_id`
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_1_a_denoise_request_tries_three_volunteers_and_blames_none_when_all_fail`

## C-VOLUNTEER-4 — Owner progress never moves backwards when a job changes volunteers
After a denoise job moves to another volunteer, the owner's queue status keeps the furthest progress reported so far until the new volunteer passes it.
Why: published Gold clients abort a denoise request whose progress regresses, so a visible restart would turn a rescued job into a client error.
Guarded by:
- `tests/test_coordinator_enhancement.py` — `test_contract_C_VOLUNTEER_4_owner_progress_never_moves_backwards_when_the_job_changes_volunteers`

