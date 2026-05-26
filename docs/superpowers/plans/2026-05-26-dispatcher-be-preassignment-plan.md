# Dispatcher BE Pre-Assignment Implementation Plan

**Date**: 2026-05-26
**Branch**: `feature/master-batch-schedule`
**Scope**: Dispatcher (Java) only. FE Python is a separate PR.
**Memory**: `project_dispatcher_be_preassignment.md`

## Goal

Let dispatcher pre-resolve N BE targets via master's `/rtp_llm/batch_schedule` and stamp each chunk body with `pre_assigned_be={server_ip,http_port,grpc_port}`. FE that recognizes the field skips its own `/rtp_llm/schedule` round-trip; FE that doesn't recognize the field silently ignores it (pydantic `extra="ignore"`) and behaves exactly as today. Both worlds work side by side.

## Non-Goals

- FE Python changes (separate PR)
- BE failure semantics on FE side (FE owns the fallback path: pre-assigned BE dead → FE retries via local `/schedule`)
- Auto-failover at dispatcher level (dispatcher does not subscribe to BE health; rare event handled at FE)

## Design Decisions (locked in)

| # | Decision | Rationale |
|---|---|---|
| 1 | `pre_assigned_be` at chunk-body top-level, sibling of `prompt_batch` / `generate_config` | Routing hint, not a generation param; clean separation |
| 2 | Field shape = exact `BatchScheduleTarget` JSON: `{server_ip, http_port, grpc_port}` | Zero re-mapping for FE; reuse existing master DTO |
| 3 | Opt-in via `DISPATCH_CONFIG.preAssignBe=false` (default) + `DISPATCH_PRE_ASSIGN_BE=true` env override | Ship dispatcher-side code path safely (no behavior change off); flip when FE is ready |
| 4 | Old FE without recognition → unknown field ignored (pydantic), goes through original `/schedule` path | Backward compat; no FE prerequisite for this PR to merge |
| 5 | Master `/batch_schedule` call fails → silently log WARN, don't stamp field, fall through to original behavior | Rare event; never block real traffic |

## File Changes

### New files

- `flexlb-api/src/main/java/org/flexlb/dispatcher/BatchScheduleClient.java`
  Interface: `Mono<List<BatchScheduleTarget>> requestTargets(int count)`
- `flexlb-api/src/main/java/org/flexlb/dispatcher/WebClientBatchScheduleClient.java`
  Implementation: HTTP POST to `<master>/rtp_llm/batch_schedule` via WebClient. Master URL = `http://localhost:<master-port>` (same JVM today; future-proof for cross-process).
- `flexlb-api/src/test/java/org/flexlb/dispatcher/WebClientBatchScheduleClientTest.java`
  Unit tests: success / 5xx / non-2xx / connect refused / count=0.

### Modified files

- `flexlb-api/src/main/java/org/flexlb/dispatcher/DispatchConfig.java`
  Add field `boolean preAssignBe = false`. Existing `EnvConfigOverrides` reflection picks it up automatically as `DISPATCH_PRE_ASSIGN_BE`.

- `flexlb-api/src/main/java/org/flexlb/dispatcher/GenericBatchHandler.java`
  Constructor takes `BatchScheduleClient batchScheduleClient` and `boolean preAssignBe`. After `splitChunks(arr)`, before fanout: if `preAssignBe`, call `batchScheduleClient.requestTargets(chunks.size()).onErrorReturn(emptyList())` (silent degrade). For each chunk-body, if targets[i] exists, set top-level `pre_assigned_be` to `BatchScheduleTarget` JSON (use ObjectMapper to serialize, then `obj.set("pre_assigned_be", node)`).

- `flexlb-api/src/main/java/org/flexlb/dispatcher/DispatcherConfiguration.java`
  Wire `WebClientBatchScheduleClient` (always created when dispatcher enabled — uses master's local URL). Pass `client` + `cfg.isPreAssignBe()` to `GenericBatchHandler`. Add `preAssignBe` to the boot WARN line so operators see it.

### Test additions

- `flexlb-api/src/test/java/org/flexlb/dispatcher/DispatchConfigTest.java`
  Add cases: default `preAssignBe=false`, env override flips it, JSON override flips it.
- `flexlb-api/src/test/java/org/flexlb/dispatcher/GenericBatchHandlerTest.java`
  3 new cases:
  1. `preAssignBe=true` + client returns N targets → every chunk body has `pre_assigned_be={server_ip,http_port,grpc_port}` matching the i-th target
  2. `preAssignBe=true` + client returns empty list (failure) → no chunk has `pre_assigned_be`, request still succeeds via fanout
  3. `preAssignBe=false` (default) → no chunk has `pre_assigned_be`, client never called
- `flexlb-api/src/test/java/org/flexlb/dispatcher/DispatcherE2ETest.java`
  1 new case: `preAssignBeStampsTargetsOnEachChunk` — mock master `/rtp_llm/batch_schedule` returns 3 targets, dispatcher splits 9-prompt batch into 3 chunks of 3, verify each chunk's recorded request body has the corresponding `pre_assigned_be` block.

## Implementation Order (TDD-friendly)

1. **DispatchConfig field** + DispatchConfigTest 3 cases (smallest unit, no deps)
2. **BatchScheduleClient interface + impl** + WebClientBatchScheduleClientTest (HTTP + JSON; mock server)
3. **GenericBatchHandler integration** + GenericBatchHandlerTest 3 new cases (mock `BatchScheduleClient`)
4. **DispatcherConfiguration wiring** + DispatcherConfigurationTest minor update (constructor signature)
5. **DispatcherE2ETest** new case (full stack)
6. Build + run all dispatcher tests
7. Commit + push

Each step keeps the tree green. Committing after step 6 (single commit) is fine because Step 1-5 individually can't ship — `BatchScheduleClient` exists but unused, etc.

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Master `/batch_schedule` slow → adds latency to every batch | Async (Mono) + fail-fast timeout (reuse `cfg.getBatchTimeoutMs()` cap); on timeout fall through to no-pre-assignment |
| `preAssignBe=true` deployed before FE supports it | Backward compat by design (decision #4); worst case = wasted `/batch_schedule` call. Tested explicitly in case where FE mock doesn't read the field |
| Master JVM lookup hardcoded localhost | Future-proof: keep master URL configurable via `DispatchConfig.masterUrl` (default `http://localhost:7001`) so cross-process deploy works without code change. **DEFERRED**: not in this PR; current same-JVM deploy uses localhost; cross-process needs separate work to run master+dispatcher in different processes anyway |
| Single point of failure: dispatcher → master `/batch_schedule` fails → all chunks lose pre-assignment | Acceptable: degrade is silent and FE still chooses BE itself. No request loss |
| `pre_assigned_be` stamped on a chunk whose target dies in the gap | FE-side fallback (out of scope); rare event |

## Acceptance Criteria

- [ ] All existing dispatcher tests still green (107 tests)
- [ ] 3 new GenericBatchHandlerTest cases green
- [ ] WebClientBatchScheduleClientTest green
- [ ] DispatcherE2ETest new case green
- [ ] `mvnw -pl flexlb-api -am compile` clean
- [ ] `git diff` shows: 2 new files + 4 modified files + 4 test additions
- [ ] Commit message follows conventional commits (`feat(dispatcher): pre-resolve BE targets via batch_schedule when DISPATCH_PRE_ASSIGN_BE=true`)
- [ ] Push to `feature/master-batch-schedule` with `--force-with-lease`

## Out of Scope (next PR)

- FE Python `pre_assigned_be` recognition + fallback
- Configurable master URL (`DispatchConfig.masterUrl`)
- Cross-process dispatcher↔master deployment
- BE health subscription on dispatcher side
