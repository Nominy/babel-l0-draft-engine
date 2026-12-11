# L0 Draft Engine

The public coordinator of the Babel GPU volunteer swarm. Gold Drafting users who opt in to volunteering register with it; it leases timing (`e2e-transcribe`), drafting (`e2e-draft`) and denoising (`enhance`) jobs to them and returns the verified results to the requesting extension. It runs no model itself and needs no GPU.

## Install and test

Python 3.11+:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```

Run it with `uvicorn l0_draft_engine.coordinator:app --host 127.0.0.1 --port 18770 --workers 1` after installing `requirements-coordinator.txt`. Keep exactly one worker: worker credentials, throughput measurements, queued jobs and leases live in process memory. `scripts/babel-l0-swarm.service` and `scripts/babel-l0-swarm-apache.conf` are a systemd unit and Apache balancer for it; `deploy/l0-switch-release.sh` switches the production release with a smoke check and rollback.

## Production

The coordinator runs on `ethernetservers` as `babel-cdenoise-r2-coordinator.service` (loopback port 18770), started from an immutable release directory under `/opt/babel/releases/` through the drop-in `zz-l0-replacement.conf` and that release's `controls/*.json`. The live release `l0-swarm-20261211-r12` is this repository's `l0_draft_engine/` at `ed61f02`. CI runs the tests and deploys nothing. Volunteers do all inference; any machine, including the home server, takes part only as a volunteer.

The timing cache lives in `/var/cache/babel-cdenoise-r2/timing` (rotating LRU, at most 4 GiB; `COORDINATOR_CACHE_DIR`, `COORDINATOR_CACHE_MAX_BYTES`). Preserve it across releases.

`/health` answers `{"ok": true, "service": "coordinator", "swarm": {"workers", "jobs", "queued"}}`. `workers` counts registrations of any kind, so only a completed `/v1/enhance` or `/v1/e2e/transcribe` request proves capacity.

## Volunteers

Volunteering is an explicit opt-in in Gold Drafting. Registration uses protocol 3 and schema v3 and lists the operations the volunteer proved on its GPU: `enhance` with its exact ZipEnhancer model, and `e2e-transcribe` (plus `e2e-draft` only with a proved LLM text decoder) with an `e2eModel` descriptor. Each worker owns one lease at a time. Per-offscreen client IDs prevent a requester from leasing its own enhancement. Leases never carry the owner's bearer token.

Successful validated work updates an in-memory per-operation throughput average (audio seconds per elapsed second, or draft tokens per second; 75% previous / 25% newest). Swarm polls prefer a strictly faster compatible idle worker that polled within three seconds; unavailable, busy, stale, undersized, wrong-model and same-client workers cannot block another eligible worker. No client-declared GPU speed is trusted.

Denoise leases are supervised (CONTRACTS.md C-VOLUNTEER-1…4). A volunteer that reports an error, uploads a bad result, or makes no request and moves no audio for `COORDINATOR_LEASE_SILENCE_SECONDS` (default 60) loses the lease, and the job goes to another volunteer that is at hand, at most three per request; past `COORDINATOR_QUEUE_SECONDS` a queued denoise job keeps waiting up to `COORDINATOR_ENHANCE_QUEUE_SECONDS` (default 60) while such a volunteer is at hand. A volunteer that fails two jobs in a row which another volunteer then completes gets no denoise leases for `COORDINATOR_BAN_SECONDS` (default 1800, doubling per repeat up to 24 h, cleared by one completed job); the record follows the public address the proxy reports, lives in memory only, and never applies to timing or drafting. The service log records every failed lease with the volunteer's own error text (`volunteer … failed enhance job …`) and every ban (`denoise volunteer … banned for … s`).

Worker registration is bounded: `COORDINATOR_MAX_WORKERS` (default 256) caps registered workers after idle workers are pruned; further registrations return HTTP 503 with `Retry-After`.

## Denoising (`/v1/enhance`)

`POST /v1/enhance` takes the owner's bearer capability, a UUID `X-Babel-Request-Id`, the strict model/source/clock manifest and one original WAV per declared lane (`audio:1` … `audio:N`, 1 to 8). A volunteer with the same ZipEnhancer model id enhances the lanes; the coordinator verifies every returned identity, digest and clock and answers with a multipart result plus one enhanced WAV per lane. `GET /v1/queue/{requestId}` reports owner-protected progress. Temporary WAVs live only until the response completes or the owner disconnects.

## Timing and drafting (`/v1/e2e/*`)

Deploy `e2e_swarm.py`, the updated coordinator and release middleware together.
Replacement support is disabled until `COORDINATOR_E2E_MODEL_FILE` names a JSON
descriptor (swarm model protocol v2) with these exact fields:

```json
{"protocol": "babel-e2e-swarm-model-v2", "release": "<model-release.json id>",
 "checkpointSha256": "<e2e.checkpointSha256>", "graphSha256": "<e2e.graphSha256>",
 "sidecarSha256": "<e2e.sidecarSha256>", "frontendSha256": "<e2e.frontendSha256>",
 "segmentationSha256": "<e2e.segmentationSha256>",
 "llm": {"textDecoderSha256": "<resources[e2e/text-decoder.json]>",
         "graphSha256": "<resources[lfm3/decoder_q8f16.onnx]>",
         "externalDataSha256": "<resources[lfm3/decoder_q8f16.onnx_data]>",
         "textAssetsSha256": "<resources[lfm3/lfm3-text.json]>",
         "vocabSha256": "<resources[lfm3/lfm3-vocab.bin]>"}}
```

Take every value from the shipped Gold `model-release.json` (or the release's
`manifest.json`). `llm: null` configures a timing-only coordinator that never drafts.

Optionally, `COORDINATOR_E2E_LEGACY_MODEL_FILE` names a protocol-v1 descriptor
(`babel-shared-e2e-webgpu-v1`: `release`, the five acoustic hashes and
`decoderSha256`, i.e. the previous deployment's `e2e-model.json`, such as the v4g
release). That release is served **for timing only**, to clients that negotiate it
(Gold < 0.4.2), so a release cutover does not interrupt their remote timestamps.

Operation policy:

| Operation | Release | Leased to | Result must prove |
|---|---|---|---|
| `e2e-transcribe` (timing) | current (v2) | workers whose descriptor matches the release's acoustic identity (`llm` may be `null`) | CTC timing words (`pipeline: shared-encoder-learned-rows-v1`, `models.e2e.llm: false`) |
| `e2e-draft` (drafting) | current (v2) | only workers whose descriptor equals the configured one **including `llm`** | LLM row text (`pipeline: shared-encoder-learned-rows-llm-v1`, `decodeConfigSha256` = `llm.textDecoderSha256`, LLM execution evidence, the timed audio's `pcmSha256`), and rows that are Gold's rendering of it: a whole learned row is exactly its LLM text; a preserved interval has exactly the word characters of the LLM words whose midpoints fall inside it (markup ignored) |
| `e2e-transcribe` (timing) | legacy (v1) | only donors whose v1 descriptor equals the legacy one; they register timing-only | its CTC timing records (`decodeConfigSha256` = `decoderSha256`, `llm: false`) |
| `e2e-draft` (drafting) | legacy (v1) | never | every draft request negotiating it answers 426 `llm-drafting-required` |

Registration rejects a different v2 descriptor (426). Other protocol-v1 descriptors
(CTC-text donors of a release that is not configured) are retired: such donors keep
their other operations (enhancement), never time or draft, and are refused (426)
when they offer nothing else. Jobs never cross releases. No path drafts with CTC text.

```text
COORDINATOR_E2E_MODEL_FILE=/opt/babel/shared-e2e-model.json
COORDINATOR_E2E_LEGACY_MODEL_FILE=/opt/babel/shared-e2e-legacy-model.json   # optional, timing only
```

Configure the coordinator before distributing new donors.

`GET /v1/e2e/capabilities` describes the release named by `X-Babel-E2E-Release`
(426 if it is not served). Without that header (Gold < 0.4.2) it describes the
first ready of the legacy release, then the current one. It answers 503 unless an
idle timing donor is available for the described release. Its top-level fields describe that release's timing (`llm: false`,
as pre-0.4.2 clients parse); `operations` reports each of its operations:
`{"e2e-transcribe": {"ready", "llm": false}, "e2e-draft": {"ready", "llm": true,
"textDecoder": {…}}}`, where drafting is ready only while an idle LLM donor exists
(never for the legacy release). `releases` maps every served release to its
`operations`.

`POST /v1/e2e/transcribe` accepts one to eight declared mono Original WAVs (`audio:1` … `audio:N`); the learned row head reads one peer lane, so three or more lanes require `multiPeer: "silent"` (each lane timed alone) or `"loudest"` (experimental per-frame loudest other lane) and are refused with 422 without it. The rule is part of the timing cache key for 3+ lanes only and is passed to volunteer leases; drafts reuse the rule their timing recorded (`models.swarmMultiPeer`). Donors
verify each upload's SHA-256 and length before inference. The coordinator validates
task/lane/model ownership, records the completed timing and uses it for
`/v1/e2e/timing/lookup` and `/v1/e2e/draft`. The same input is answered from the
owner's cached timing; other Original input of the same owner (an older release, or
re-captured audio such as a lane that was missing before) is re-timed and replaces it.

`POST /v1/e2e/draft` requires `"text": "llm"`. Errors carry a JSON `code` beside
`detail`: `llm-drafting-required` (426, a client that did not opt in to LLM rows or negotiated the legacy release),
`no-llm-drafting-capacity` (503, no idle LLM donor), `original-audio-required`
(428, no cached LLM row text yet: re-send as multipart `payload` with `tracks` plus
the timed `audio:N` Original WAVs), `original-audio-lane-missing` (409, the re-send
lacks a lane the task was timed with). A re-send is bound to the timing by lane: each
timed lane's audio is leased in the timing's order under its field name, whatever
fields or extra lanes the client sent, and the result must carry the timing's per-lane
PCM digests. The first draft leases the Original audio to an
LLM donor, which returns the rows and the LLM row text (`draftText`); the
coordinator caches that text bound to owner and timing input (`e2e-llm-v2-`
namespace) so later drafts and single-row drafts are render-only leases without
audio. Leases never contain the owner's bearer token. Replacement entries use the
`e2e-v2-`/`e2e-llm-v2-` cache namespaces and share the existing total LRU byte
budget; preserve this private cache across restarts. Old direct-host-only timing
is not automatically migrated—clients may need to recapture Original audio after
the routing cutover.

`/v1/e2e/queue/{requestId}` is owner-protected and reports actual donor phase,
lane/model and completed/total counts. STOP/lease loss prevents new donor neural
work and is observed between GPU runs and row decodes. Capability matching is not
proof of lexical quality: rollout verification must include actual recognition.
Exercise transcription **and LLM drafting** with a real admitted donor, plus
wrong-owner lookup rejection, before activating the public route.
