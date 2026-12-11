# L0 Draft Engine

## Current official WebGPU runtime

The current release uses the shared browser GigaAM/C-denoise runtime for L0 and the packaged ZipEnhancer GPU runtime for denoising. Build/package it from Gold Drafting and follow the [current-release deployment guide](../gold-drafting-extension/deploy/inference-release/README.md). Install `requirements-webgpu.lock` and the pinned Playwright package, preserve a dedicated Chromium profile, and set `LOCAL_ENGINE_RUNTIME=c-denoise-webgpu` plus `LOCAL_ENGINE_REQUIRE_CURRENT_RELEASE=1`. Startup proves ZipEnhancer on hardware WebGPU by enhancing two generated lanes through the request path (CONTRACTS.md C-ENHANCE-2); it loads no speech model and needs no network. Timing and drafting are served only when the `model-release.json` packaged beside the worker is this release; a runtime packaged for another speech model (every Gold build since 0.3.x) denoises 1–8 lanes and answers `/v1/transcribe` and `/v1/draft` with 503. Software adapters and CPU neural fallback are rejected. `scripts/Smoke-Enhance-WebGPU.py --base-url … --audio … --report …` posts real 1-, 2-, 3- and 8-lane `/v1/enhance` requests with a foreign client build and checks every returned lane.

The Docker, `Start-Windows.ps1`, and `Start-Mac.sh` instructions below describe the legacy GigaAM/SBERT stack, not this release. Use `Start-WebGPU.ps1` for the current Windows deployment. The public coordinator needs only `requirements-coordinator.txt`, never model weights, Chromium, or a GPU.

All uncached operations try official services before the volunteer swarm. Official enhancement checks the model ID, source-graph identity and hardware provider before uploading audio; client and backend implementation fingerprints may differ. The engine verifies the returned implementation fingerprint against its own prepared capability, not the client's build. Returned pairs remain bounded and checked for source identity, order, clocks, canonical WAVs and digests before release. Original/output temporary files live only through the request/response; the requester retains its existing one-pair cache.

Successful validated work updates an in-memory per-operation throughput average (audio seconds per elapsed second, or draft tokens per second; 75% previous / 25% newest). Official endpoints use that ranking, retaining configured order for equal/unmeasured capacity. Swarm polls prefer a strictly faster compatible idle worker that polled within three seconds; unavailable, busy, stale, undersized, wrong-model and same-client workers cannot block another eligible worker. No client-declared GPU speed is trusted.

Denoise leases are supervised (CONTRACTS.md C-VOLUNTEER-1…4). A volunteer that reports an error, uploads a bad result, or makes no request and moves no audio for `COORDINATOR_LEASE_SILENCE_SECONDS` (default 60) loses the lease, and the job goes to another volunteer that is at hand, at most three per request; past `COORDINATOR_QUEUE_SECONDS` a queued denoise job keeps waiting up to `COORDINATOR_ENHANCE_QUEUE_SECONDS` (default 60) while such a volunteer is at hand. A volunteer that fails two jobs in a row which another volunteer then completes gets no denoise leases for `COORDINATOR_BAN_SECONDS` (default 1800, doubling per repeat up to 24 h, cleared by one completed job); the record follows the public address the proxy reports, lives in memory only, and never applies to timing or drafting. The service log records every failed lease with the volunteer's own error text (`volunteer … failed enhance job …`) and every ban (`denoise volunteer … banned for … s`).

Worker registration is bounded: `COORDINATOR_MAX_WORKERS` (default 256) caps registered workers after idle workers are pruned; further registrations return HTTP 503 with `Retry-After`.

The finite owner deadline reserves up to the configured swarm queue-plus-lease duration, capped at half the remaining time. Official attempts share the earlier phase so one stalled endpoint cannot consume every fallback opportunity. Transport failures, invalid results, HTTP 408/429 and server errors allow fallback; ordinary input-validation errors are not retried through the swarm.

### Managed deployments and home maintenance

| Deployment | Supervision | Local / public-loopback port | State |
|---|---|---|---|
| Windows combined L0 + single-pass FP32 ZipEnhancer 0.2.52 | `Babel Official GPU Engine 0.2.52`, `Babel Official GPU Reviewgen Tunnel 0.2.52` | 8774 / 28774 | Verified FP32 primary; no numerical retry or duplicate recovery assets |
| Windows combined L0 + ZipEnhancer 0.2.51 | `Babel Official GPU Engine 0.2.51`, `Babel Official GPU Reviewgen Tunnel 0.2.51` | 8773 / 28773 | Verified inference with protocol-compatible local recovery progress |
| Withdrawn 0.2.50 combined service | `Babel Official GPU Engine 0.2.50`, `Babel Official GPU Reviewgen Tunnel 0.2.50` | 8772 / 28772 | Retained for rollback; excluded from the active pool |
| Previous combined 0.2.49 service | `Babel Official GPU Engine`, `Babel Official GPU Reviewgen Tunnel` | 8771 / 28771 | Compatibility-patched; operator-stopped after GPU-memory preflight failure |
| Previous ASR-only service | Existing service/tunnel retained | public 28770 | Retained for rollback; excluded from the active pool |
| Home combined service | `babel-official-inference.service`, `babel-official-inference-tunnel.service` | 8769 / 38770 | Inference stopped/disabled and excluded pending numerical validation |

The active public pool is `COORDINATOR_BACKEND_URLS=http://127.0.0.1:28774,http://127.0.0.1:28773,http://127.0.0.1:28771`: the new FP32 primary, the progress-safe previous version, and the published previous-model service. Withdrawn/duplicate official routes are not charged a share of the attempt budget. The coordinator service/drop-in is `babel-cdenoise-r2-coordinator.service`; its timing cache is preserved. Current Windows files are in `D:/babel_deployments/official-inference-20261012-r3`; older services/directories and versioned donors remain intact during rollout. The primary-FP32 model hash is `e49ff4eddca319ade69d7c34f10f5c67dab8bd39060b273fb070edd107fa5bbc`. ZipEnhancer itself no longer requires `shader-f16`; the combined GigaAM/C-denoise service still does. The 0.2.51 Store review is not replaced by this root-fix preparation.

The 2026-11-06 compatibility hotfix removes obsolete client-build fingerprint equality
from the three official engine deployments without changing their model assets.
Their existing scheduled engine tasks now launch the actual workloads in
`psmux` sessions `babel-official-8774-20261106`, `babel-official-8773-20261106`
and `babel-official-8771-20261106`; reverse tunnels are unchanged. Each deployment's
`.control-20261106/` retains status, events, server logs and terminal receipts.
`node D:/babel_deployments/official-control-20261106/launch.mjs stop|resume ROOT PORT`
requests a bounded 900-second drain or resumes startup; an operator STOP suppresses
scheduled restarts. Server/model preflight is the restart boundary. Completed HTTP
requests are never replayed. The previous service/browser configuration and patched
files are backed up in `.runs/remote-denoise-20261106/hotfix/backup`.
The oldest standby (8771) is patched but operator-stopped after its ASR preflight
failed with `std::bad_alloc` under GPU memory pressure; do not count it as ready.

Since 2026-12-10 the denoise pool `COORDINATOR_BACKEND_URLS=http://127.0.0.1:28774` is served again, by
`D:/babel_deployments/official-inference-20261210-r5` on local port 8774 through the re-enabled
`Babel Official GPU Reviewgen Tunnel 0.2.52`. r5 is r4's engine with the Gold 0.4.15 runtime: it denoises
1–8 lanes with the vocal-guard ZipEnhancer (`zipenhancer-v3-vocal-2026-12-10-r1`) and serves no timing or
drafting. The coordinator accepts only that model, from volunteers and from official engines; r4 (Gold 0.4.11,
`zipenhancer-webgpu-2026-10-09-r1`) is stopped with a persistent `STOP` and no longer matches. Control:
`node D:/babel_deployments/official-control-20261106/launch.mjs stop|resume D:/babel_deployments/official-inference-20261210-r5 8774`
(psmux session `babel-official-8774-20261106`, receipts in its `.control-20261106/`). No scheduled task
starts the engine: after a reboot it stays down until `resume`, and the coordinator falls back to volunteers.
After a worker crash or RPC timeout its `/health` stays `ok:false` until `stop` and `resume`. The three older
deployments accept exactly two lanes and answer 422 to anything else, which the coordinator does not retry
through the swarm; they are out of the pool and must not be put back.

Home maintenance upgraded the pinned driver to NVIDIA 615.71.09 open-kernel DKMS, preserved kernel 6.12.95 and the VPN module, and rebooted successfully. CfT 157.0.8097.0 exposes hardware `shader-f16` without a bypass. Desktop/Sunshine, the old Docker GPU service and tunnels were restored before a later host/network outage. Rollback packages, initramfs/config backups and the stopped pre-migration browser profile are retained under `/var/backups/babel-nvidia-20261011`.

Functional preflight and public-sample HTTP inference passed on home, but its enhanced waveform still differs from the Windows reference by 4.565% relative RMS error; a quiet input and silent-tail case also differ. All 54 deployed core files, 424 generated shaders and 541 uploaded weight/input buffers matched across platforms. The numerical cause is not yet established; do not equate adapter availability or HTTP 200 with acceptance, weaken validators, or add port 38770 to the pool. Direct, relay and private SSH routes subsequently became unreachable, and the operator deferred further home work until physical/network access is restored.

Those home waveform measurements used the older mixed-precision graph. They neither validate nor reject the new single-pass FP32 primary: home must be reconnected and independently revalidated before it is admitted again.



## Linux: Docker

Install Docker Engine, Docker Compose, an NVIDIA driver, and NVIDIA Container Toolkit. From this directory:

```sh
docker compose up --build --detach
curl --fail http://127.0.0.1:8767/health
docker compose logs --follow
```

The service binds only to `127.0.0.1:8767`. Models download on first use: GigaAM `v3_ctc` and `kontur-ai/sbert_punc_case_ru`. Downloads persist in the `model-cache` volume; local `models/` is mounted read-only at `/models`.

## Windows: Python

Install 64-bit Python 3.11 and a current NVIDIA driver. From PowerShell in this directory:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\Install-Windows.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\Start-Windows.ps1
```

The installer creates `.venv`, installs CUDA-enabled PyTorch and the engine, and creates `.env` from `.env.example` if absent. The launcher reads `.env`, checks CUDA, and starts `http://127.0.0.1:8767`; downloads stay under `.cache`.

From a second terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8767/health
```

Installer options: `-PythonExecutable C:\path\to\python.exe`, `-TorchIndexUrl <official-wheel-index>` (default CUDA 12.8), `-Recreate` (replaces `.venv`). Launcher options: `-PreflightOnly`, `-Port <port>`.

## macOS: native Apple Silicon Metal

Use an Apple Silicon Mac with macOS 14 or newer, **native arm64 Python 3.11** (the Python 3.11 macOS universal2 installer from python.org works when run natively), and **ffmpeg on PATH**. GigaAM requires ffmpeg even for raw WAV input. Install a native Apple Silicon ffmpeg build; if you use Homebrew, `brew install ffmpeg` supplies it. Run Terminal without Rosetta. No NVIDIA driver, CUDA, or Docker is required; Docker Desktop does not expose the Mac's Metal GPU to this engine.

From this directory:

```sh
./scripts/Install-Mac.sh
./scripts/Start-Mac.sh --preflight-only
./scripts/Start-Mac.sh
```

If `python3.11` is not on PATH, install with `./scripts/Install-Mac.sh --python /absolute/path/to/python3.11`. The installer creates `.venv`, installs official PyPI wheels (`torch>=2.14`, `torchaudio>=2.11` on Apple Silicon) and the editable engine with `setuptools<82`, then verifies actual MPS execution. An existing `.venv` must also use native Python 3.11; move or remove an incompatible environment before reinstalling. The installer creates `.env` only if absent and explicitly selects `LOCAL_ENGINE_DEVICE=mps`; it never overwrites existing configuration.

The launcher binds only to `http://127.0.0.1:8767` (`--port 8768` changes the port). `--preflight-only` imports the inference dependencies and executes FP32 and FP16 Metal operations without downloading models or starting the server. Full model loading and inference happen on the first request, so preflight alone does not verify a model checkpoint.

```sh
curl --fail http://127.0.0.1:8767/health
```

Model downloads persist across launches: Hugging Face under `.cache/huggingface`, Torch under `.cache/torch`, and GigaAM under `~/.cache/gigaam`; temporary files use `.cache/tmp`. `HF_HOME`, `TORCH_HOME`, and `TMPDIR` override those respective launcher defaults. The required ffmpeg installation also supports `LOCAL_ENGINE_PREPROCESSING=afftdn`.

The macOS launcher reads simple `NAME=value` assignments from `.env`, ignores blank lines and full-line `#` comments, and strips matching outer single or double quotes. Values are literal: no shell commands, variable expansion, `export` statements, or inline comments. An already-exported environment variable takes precedence over `.env`. The launcher defaults to `mps` and rejects any other device; both `PYTORCH_ENABLE_MPS_FALLBACK` and `PYTORCH_MPS_FAST_MATH` must be unset or `0` and are forced to `0` before importing PyTorch. Unsupported Metal operations fail visibly instead of silently running on CPU.

### Durable local service

After installing the environment and configuring `.env`, stop any foreground engine and run:

```sh
./scripts/Install-MacService.sh
```

This installs `~/Library/LaunchAgents/com.babel.l0-draft-engine.plist` for your normal login user, without sudo. The service starts immediately and at login, survives terminal closure, and automatically restarts after a crash. It stays loopback-only at `http://127.0.0.1:8767`; `--port 8768` selects another port. Re-running the installer replaces the existing service, but it will not kill an unrelated process occupying the requested port.

The LaunchAgent uses this checkout, its `.venv`, and `.env` directly. Keep them in place. Put private checkpoints under `models/` rather than Downloads/Desktop/Documents, whose background access can be restricted by macOS privacy permissions. The installer records an explicit PATH so Homebrew ffmpeg is available outside your terminal. Shell-only environment overrides are not copied into the service; put persistent settings in `.env`.

```sh
# Inspect the service
launchctl print "gui/$(id -u)/com.babel.l0-draft-engine"

# Restart after editing .env; interrupts any active requests
launchctl kickstart -k "gui/$(id -u)/com.babel.l0-draft-engine"

# Stop and uninstall autostart; preserves models, .env, and logs
./scripts/Install-MacService.sh --remove
```

Logs append to `.logs/engine.out.log` and `.logs/engine.err.log`. The Mac must be awake and your user logged in; this is not a pre-login system daemon and does not prevent sleep.

### Reverse tunnel target

`scripts/Install-MacTunnel.sh`, `scripts/Install-DurableService.ps1` and `scripts/Run-Durable.ps1` open a reverse SSH tunnel to the coordinator host. The destination is not stored in the repository: pass it as `--target user@host` / `-TunnelTarget user@host`, or set `L0_TUNNEL_TARGET`. Already-installed services keep the target they were installed with.

### MacBook backend (detached)

The public Apache vhost on `ethernetservers` routes current-release requests through `babel-cdenoise-r2-coordinator.service` on loopback port 18770. Trusted engines must not be Apache hot standbys: they accept JSON timing, not the public task-ID/capability contract. `COORDINATOR_BACKEND_URLS` selects the official pool; add an endpoint only after real two-lane L0/draft and enhancement verification, not merely host or container health. Current ports and activation status are listed in the managed deployments table above.

The Mac backend (`127.0.0.1:38767`) remains detached. Restore public participation only with the current shared WebGPU backend, a dedicated profile/tunnel, and real release-compatible transcription plus completed-label drafting. The legacy Metal/SBERT launcher does not satisfy this contract. Add a verified endpoint to `COORDINATOR_BACKEND_URLS`, never directly to the public Apache balancer.

`/health` can report `{"ok":true,"service":"coordinator","backendsAvailable":false}` while a volunteer is available. Confirm inference with `/v1/transcribe` followed by `/v1/draft`, not health alone.

### Browser volunteer inference

Deploy the coordinator into an immutable release directory on `ethernetservers`; the active path is selected by the `babel-cdenoise-r2-coordinator.service` drop-in. Keep exactly one Uvicorn worker because worker credentials, throughput measurements, queued jobs, leases and in-flight timing joins are in process memory. Production timing cache remains `/var/cache/babel-cdenoise-r2/timing` (rotating LRU, at most 4 GiB); `COORDINATOR_CACHE_DIR` and `COORDINATOR_CACHE_MAX_BYTES` configure it. Preserve that private writable directory across coordinator updates. Inspect `systemctl cat/status babel-cdenoise-r2-coordinator` and the public `/health` swarm counts, then exercise both operations.

The extension generates a random per-task bearer capability before its first timing upload and persists it by canonical `taskId`; send `Authorization: Bearer <token>` on all three public inference requests. `POST /v1/transcribe` accepts one to eight mono WAV tracks (`audio:1` … `audio:N`) and multipart `payload` with the canonical task ID. It returns one track per lane with word tokens, S2 segments, sample rate, and processed PCM digest, plus the echoed `accessToken`. `POST /v1/timing/lookup` with JSON `{"taskId":"..."}` returns cached timing (404 for a missing or unauthorized task); it also waits for an authenticated in-flight timing job. Cached and in-flight timing are private to the pair of task ID and capability digest: another browser capability can independently transcribe the same task without accessing or blocking the first browser's timing. Within that pair, repeat uploads reuse timing only when the ordered lane/audio-file digest mapping and requested preprocessing match; different input returns 409. Omitted preprocessing is distinct from either explicit mode because the backend selects its default. `POST /v1/draft` with JSON `{"taskId":"..."}` (optionally `{"options":{"preserveRows":[...]}}`) waits for the same private first stage and dispatches punctuation only, without audio. Timing is not exposed to a caller merely knowing the task ID.

The coordinator writes version-2 timing cache records with no raw bearer token. On startup it deletes the old task-ID-only cache files rather than migrating records that lack lane and preprocessing identity. Existing browser capabilities remain valid, but their first lookup after this cutover returns 404 until they upload audio again.

Volunteering is a separate explicit opt-in, not a consequence of selecting local transcription or remote enhancement. The registration transport retains protocol 3 and schema v3. ZipEnhancer advertises its exact packaged enhancement model; the current L0 replacement advertises `e2e-transcribe` (and `e2e-draft` only with a proved LLM text decoder) plus an `e2eModel` descriptor after its installed bundle passes a WebGPU test. Legacy `transcribe`/`draft` workers remain distinct and cannot lease replacement jobs. Each worker owns one lease at a time. Enhanced uploads/results are request-scoped and never enter the donor's one-pair cache. Per-offscreen client IDs prevent a requester from leasing its own enhancement. Audio and lease credentials are discarded when the request ends.

Distribute the timing-first extension from the same coordinated release as the coordinator and trusted engine: run `npm run build:core` and `npm run build:zip -- --no-build` in `drafting/gold-drafting-extension` from the workspace root, then use its existing manual Chrome Web Store release workflow. Deploying the coordinator alone does not upgrade installed extensions or their volunteer protocol.

### Shared-E2E L0 replacement donors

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

Configure trusted upstreams independently of the legacy ensemble pool:

```text
COORDINATOR_E2E_MODEL_FILE=/opt/babel/shared-e2e-model.json
COORDINATOR_E2E_LEGACY_MODEL_FILE=/opt/babel/shared-e2e-legacy-model.json   # optional, timing only
COORDINATOR_E2E_BACKEND_URLS=http://127.0.0.1:28779
COORDINATOR_E2E_KEY_FILE=/etc/babel/shared-e2e-upstream.key
```

The key file contains only the upstream service key and must be private to the
service account. No key is sent to donors. An empty official pool permits
swarm-only execution. Official services serve timing only; official GPU drafting
capacity is a managed Gold volunteer of the current release. Configure the
coordinator before distributing new donors, then route the public `/v1/e2e/*` API
through the coordinator rather than directly to an official Node service. Preserve
the existing public URL and owner bearer header; leave legacy and enhancement
routes intact.

`GET /v1/e2e/capabilities` describes the release named by `X-Babel-E2E-Release`
(426 if it is not served). Without that header (Gold < 0.4.2) it describes the
first ready of the legacy release, then the current one. It answers 503 unless an
exact-compatible official timing service or idle timing donor is available for the
described release. Its top-level fields describe that release's timing (`llm: false`,
as pre-0.4.2 clients parse); `operations` reports each of its operations:
`{"e2e-transcribe": {"ready", "llm": false}, "e2e-draft": {"ready", "llm": true,
"textDecoder": {…}}}`, where drafting is ready only while an idle LLM donor exists
(never for the legacy release). `releases` maps every served release to its
`operations`.
Official capability checks happen before uploading audio. Confirmed official
failures can fall back to a matching donor; a lost response to an admitted POST is
reconciled by owner lookup and is not blindly replayed on the swarm.
When an official service is selected, discovery preserves its actual application,
runtime, graph and verification metadata so compatible installed clients do not
lose provenance through the coordinator. Private-validation hosts and non-boolean
readiness/safety flags are not admitted. Donor-only discovery does not invent an
official application's identity.

`POST /v1/e2e/transcribe` accepts one to eight declared mono Original WAVs (`audio:1` … `audio:N`); the learned row head reads one peer lane, so three or more lanes require `multiPeer: "silent"` (each lane timed alone) or `"loudest"` (experimental per-frame loudest other lane) and are refused with 422 without it. The rule is part of the timing cache key for 3+ lanes only and is passed to official backends and volunteer leases; drafts reuse the rule their timing recorded (`models.swarmMultiPeer`). Donors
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
Exercise official-unavailable transcription **and LLM drafting** with a real admitted
donor, plus wrong-owner lookup rejection, before activating the public route.


### Idle model memory

`LOCAL_ENGINE_MODEL_IDLE_SECONDS=300` unloads both models after five minutes without an inference request. Accepted uploads, queued work, and running inference keep models resident; `/health` polling does not extend the timeout. Unloading drops model references, collects garbage, and releases the selected GPU allocator's unused cache. The next request transparently reloads the configured models, so the first request after idle has additional loading latency.

The HTTP/Python runtime remains resident; idle memory is not zero. Model files remain cached on disk. `/health` reports `loaded: false` after eviction, while `cached: true` means the local checkpoint still exists. Set the timeout to an integer from 1 to 86400 seconds, or `0` to keep models resident indefinitely. Restart the service after changing `.env`.

### Precision and device selection

CUDA and MPS use the same model precision policy: GigaAM is loaded with `fp16_encoder=False`, retaining FP32 weights and preprocessing, while the upstream encoder uses FP16 autocast on GPU. Punctuation uses FP16 on both CUDA and MPS. CPU uses FP32. There is no quantization, blanket CPU fallback, or reduced-precision fast-math mode in the macOS launcher. Matching dtypes does **not** guarantee bit-identical cross-backend results; CUDA and Metal kernels can produce numerical differences and occasionally different transcripts or punctuation.

For direct Python/uvicorn launches, `LOCAL_ENGINE_DEVICE` accepts `mps`, `cuda`, or `cpu`; the default is `mps` on native Apple Silicon macOS and `cuda` elsewhere. CPU is explicit opt-in, not an automatic fallback. `Start-Mac.sh` intentionally requires `mps`; to deliberately use CPU, run the application directly, for example:

```sh
LOCAL_ENGINE_RUNTIME=legacy LOCAL_ENGINE_DEVICE=cpu .venv/bin/python -m uvicorn l0_draft_engine.app:app --host 127.0.0.1 --port 8767
```

Direct uvicorn launches do not import `.env`; export any other required settings yourself. Without `LOCAL_ENGINE_RUNTIME=legacy`, `Settings.from_env()` selects the WebGPU runtime; the Docker, Windows and macOS legacy launchers set it for you.

## Configuration

Copy `.env.example` to `.env` before customizing Docker settings. No model weights ship in the repository or image. For private checkpoints, place them in `models/` and set:

```env
LOCAL_ENGINE_GIGAAM_MODEL=/models/my-gigaam.ckpt
LOCAL_ENGINE_PUNCTUATION_MODEL=/models/my-punctuation-model
```

On Windows, use absolute Windows paths instead; on native macOS, use absolute macOS paths (for example `/Users/you/models/my-gigaam.ckpt`), not Docker's `/models` path. `LOCAL_ENGINE_MAX_INFLIGHT_REQUESTS` accepts 1–64 (default 3, including the running request).

Trusted endpoints are `/health`, `/v1/transcribe`, `/v1/draft`, and `/v1/enhance` when the current WebGPU capability is available. Transcription requires `X-Babel-Local-Engine: 1` and multipart `payload` plus its two declared mono WAVs. Drafting uses the same proxy header and JSON `{"timing":<transcription response>,"options":<optional draft options>}`. Current-release calls also carry `X-Babel-Inference-Release`. Enhancement accepts its strict model/source/clock manifest plus one original WAV per declared lane (`audio:1` … `audio:N`, 1 to 8, in manifest order) and returns a verified multipart result plus one enhanced WAV per lane; it preserves sample rate/frame count. Use a unique request ID for progress. Models download on first preparation; readiness is not advertised before both real GPU preflights succeed.
