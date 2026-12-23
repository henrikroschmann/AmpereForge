# Forge Context — explicit semantic memory

Research question: can a 27B local coding agent do less inference work without losing task state? Inspired by [You don't need long context](https://arxiv.org/abs/2611.05306), [Letting Models Manage Their Own Context](https://arxiv.org/abs/2611.34147) and [Semantic Context Handoff](https://arxiv.org/abs/2611.24357). Their reported results are not measurements of AmpereForge. Preserve 196608 maximum context; compare smaller working budgets rather than shrinking the engine.

## Architecture

Forge Context is a client/harness-side library, separate from the gateway and GPU allocator. No silent prompt rewrite, gateway persistence, or changes to ordinary chat completions. A trusted harness explicitly archives observations, asks the model for a structured checkpoint, validates references and commits it using compare-and-swap versioning. The next request carries the original objective and constraints, checkpoint and new evidence. Old observations are retrievable by exact content digest. Evidence and summaries are untrusted data, not instructions. Checkpoint schema and valid references do not establish factual truth.

The local SQLite store keeps immutable task data, append-only evidence and versioned checkpoints. Session isolation is enforced in queries; this is not multi-tenant authentication. The database directory must be private (0700), database 0600, no symlinks. Raw evidence IS persisted, unencrypted, when used. Per-session byte and checkpoint limits are logical quotas, not a global disk cap. Use a separate store per trusted workflow; manage retention and securely dispose of sensitive data according to local policy. No paths or arbitrary commands are accepted as retrieval references. Default benchmark deletes temporary evidence on normal exit; abnormal termination can leave it on disk. No real repository or private data should be used in the initial experiments.

## First experiment

Against an already running direct, isolated RTX 3090 backend (not the gateway):

```bash
python3 bench/context_compaction.py --isolated --thresholds 0 24000 40000 72000 --output-dir /tmp/forge-context-full
```

Shorter smoke:
```bash
python3 bench/context_compaction.py --isolated --chunk-tokens 1500 --incidents 6 --thresholds 0 6500 --repeat 1 --output-dir /tmp/forge-context-smoke
```

Each arm receives identical seeded synthetic observations for a trial. The agent acknowledges each exact incident code, then must recover all codes at the end. Compaction is model-generated, never an oracle summary. The full-history control has the same optional exact evidence retrieval protocol. All arms retain the task, preserve the same model parameters, use a unique early prefix, and rotate arm order across trials. Threshold 0 disables compaction. The benchmark preflights the chat template using /tokenize with messages, checks actual reported input usage and completion reason, and rejects oversized observations rather than truncating. The vLLM 0.33.0 source confirms that the chat tokenizer accepts messages, add_generation_prompt and chat_template_kwargs; live parity is still unverified. If reported usage differs from preflight, the arm fails rather than treating an estimate as exact. Compaction and retrieval generation costs are counted; wall time includes per-arm tokenization and SQLite operations, excludes shared fixture preparation. Cached-token reporting is null if missing. Reports exclude model text and evidence. --keep-evidence retains synthetic checkpoints for debugging.

Acceptance: all facts correct, at least one actual compaction in each compact arm, no overflow or truncation. Compare per-arm wall time, total prompt/completion tokens (including compaction), cached tokens and maximum actual prompt. A smaller peak is not necessarily a faster task. No claim of SWE-bench performance: this is a recall/retention probe, not a realistic coding task or a full agent harness. Follow with repository-level tasks, tool calls, repeated summaries, misleading/stale observations, constraints, image evidence and independent test execution. Do not enable automatic compaction by default based on this probe.

## Next stages

- Explicit OpenCode integration: inspect its current compaction/plugin API before designing an adapter. No dependency or client modification yet.
- Budget controller: compare 24k, 40k and 72k triggers using actual task wall time, quality, cache-hit rate and summary cost.
- Retrieval: add bounded search over session evidence, provenance checks, optional exact excerpts and explicit retention/delete controls. No untrusted model-supplied path access.
- Cache-aware compaction: retain stable exact system/tool prefixes. Suffix reuse or recurrent-state splice must remain an independent engine experiment with numerical/correctness gates.
- Semantic state space experiments: compare single-action checkpoints only after moderate thresholds pass. Do not equate syntactic state validity with correct reasoning.

No physical GPU or external benchmark results are asserted. Existing vLLM pin and README badge contract remain unchanged.


## Faster compaction: record projection versus summarization

Recent directions: [ReCAP](https://arxiv.org/abs/2609.40118) reports approximately 95% lower estimated compaction/cold-restoration latency compared with Codex summarization on two tested models; [CompactionBench](https://www.preprints.org/manuscript/202611.0780) identifies synchronous summary generation and cache discontinuity as costs; [You Don't Need Long Context, You Need the Record](https://arxiv.org/abs/2611.39334) studies lighter compaction with original records. These are external findings, not measurements on our 3090.

The experiment now runs the same full-history control plus two policies for each requested threshold by default:

- summary: rolling model-generated structured checkpoint, with all summary generation cost counted.
- record: deterministic projection of actual model acknowledgements and exact evidence references; retain one recent complete turn by default, or fall back to zero recent turns if the measured budget cannot fit. Older projected messages are immutable and append-only. A checkpoint is committed only after the prospective prompt fits. No extra generation request for compaction. The model still does the observation and final-answer inference.

This is a narrow synthetic structured-observation workload. Record mode does not infer a fact from an arbitrary tool output or magically summarize reasoning; it preserves already produced acknowledgements. The benchmark checks immediate acknowledgements against ground truth for both arms, but record mode stores the actual output, not the expected answer. A real coding integration needs structured action results, file/diff/error identifiers, tool-call/result boundaries, searchable evidence and explicit decisions. Do not treat this synthetic case as general lossless semantic compaction.

Compare both policies at the same thresholds using the commands above, or select `--policies summary record` explicitly. `--keep-recent 0` selects record-only projection, while 1 retains the last complete observation where it fits. The report now includes compaction wall time, compaction LLM calls, tokenizer calls and tokenizer wall time. Every unchanged prospective token count is passed to the generation validation rather than tokenizing the same prompt again; actual server usage still must match. Summary and record candidates are checked before checkpoint commit. Stable earlier record bytes may improve prefix reuse, but exact token reuse depends on template, engine, eviction and cache residency. Rewriting the first newly compacted turn still invalidates later prefix blocks.

Future: incremental extraction of structured events from tool metadata at observation time; bounded search; delta summaries for only ambiguous reasoning; an adaptive benefit model based on observed prefill/decode/cache costs. With one GPU, proactive summarization is only useful if it can exploit actual idle periods (for example during long tool execution); it is not free parallel GPU work. A separate small CPU summarizer is a separate quality/latency experiment, not the default.


## Real tool-event integration contract (experimental)

The Python harness can explicitly record complete OpenAI-shaped function call/result exchanges, user messages, and decisions. No tool is executed by Forge Context. The ledger archives canonical JSON, maintains a transactional sequence, and indexes original evidence in SQLite FTS5. The search interface accepts bounded literal lexical terms and returns exact evidence references and character-offset excerpts. This is lexical search, not vector search. Only ledger events are indexed; older legacy Store archives are not backfilled.

```python
from forge_context.store import Store
from forge_context.ledger import Ledger

with Store("/private/new-session-store", create=True) as store:
    store.new_session("coding", "Fix the failing tests", ["Preserve public API"])
    ledger = Ledger(store)
    ledger.append("coding", 0, "dialogue", [
        {"role": "user", "content": "Investigate the failing test."}
    ])
    ledger.append("coding", 1, "tool_exchange", [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call-1", "type": "function", "function": {
                "name": "read_file", "arguments": '{"path":"tests/test_api.py"}'
            }}
        ]},
        {"role": "tool", "tool_call_id": "call-1", "content": "Test body..."}
    ], note="Read API test; original result archived.")
    snapshot = ledger.snapshot("coding", "You are a coding agent.")
    hits = ledger.search("coding", "API test", limit=3)
    # Pass your actual renderer/token counter as count_tokens below, including
    # the same tool definitions and chat template used for generation.
```

When the working budget is exceeded, call ledger.compact(session, system, snapshot.head, snapshot.version, count_tokens, target_input=40000, output_reserve=8192, max_context=196608, keep_recent=2, pending=[...]). After a committed result, obtain a fresh snapshot and revalidate actual usage before generation. The function measures prospective input including pending messages, does not truncate, and refuses to commit if the smaller prompt cannot meet both target and hard budgets. A concurrent append or compaction invalidates the plan. Callers must also handle ordinary snapshot staleness when sending requests.

Only explicitly annotated pure assistant tool-call exchanges are eligible for projection. Every tool call must have exactly one corresponding result; groups are atomic. Older records become small immutable evidence-reference messages. Unannotated calls, nonempty assistant text, extra assistant fields (including reasoning), user messages, decisions and recent event groups remain verbatim. Notes are supplied by the trusted harness and are not independently validated facts. Projection changes semantic context and cannot guarantee identical model behavior. No automatic summary fallback is executed: a needs_selective_summary_or_retrieval result leaves the cursor unchanged and asks the harness to decide. Stable record bytes do not guarantee KV reuse. Current snapshots rebuild all events, and exact tokenization remains a measured cost; optimize that only after profiling.

The same private SQLite store constraints apply. Raw tool arguments, results, user text, reasoning if supplied, and search index contents persist unencrypted. Do not expose this to untrusted clients or archive credentials. FTS5 duplicates indexed text, so the existing logical evidence quota is not a physical disk quota. At most 2048 events per session; the ledger does not yet support pruning, secure deletion, or global capacity limits. Only use in explicitly enabled trusted local harnesses. No OpenCode plugin, remote API, or automatic gateway rewriting is enabled. No GPU or actual coding-quality result is claimed.


## Selective fallback and agent-callable memory tools

Advertise forge_context.memory_tools.SCHEMAS in a trusted harness. Dispatch binds the session outside model arguments; search returns up to three 4096-character excerpts, read returns at most 4096 characters. The harness must cap cumulative retrieval and tool calls and validate actual rendered context. This is a Python integration contract, not an installed OpenCode plugin or remote tool service.

For an unannotated pure tool exchange, forge_context.selective.prepare_note constructs a request containing only that original event and immutable task, with measured input and output limits (defaults 12000 total tokens and 256 output tokens). The harness executes that request explicitly, validates the response, and calls approve_note(..., approved=True) only after accepting the note. No model is invoked by this library. Annotation is a separate immutable record using head/version compare-and-swap. It cannot change an event behind the projection cursor or compact protected assistant reasoning/user instructions. Original evidence is never rewritten. If an event is too large, use bounded retrieval or a separately designed chunked summary workflow; do not silently truncate. Annotate before the event crosses the cursor. Notes are not verified facts.

forge_context.cost.compare compares same-horizon scenarios using caller-provided uncached prefill tokens, output tokens, measured per-depth rates, extra costs and compaction time. Include the cold-prefix miss after editing. It returns an estimate, never a measured speedup. An optional benefit(old_input_tokens,new_input_tokens) callback in Ledger.compact may defer compaction below the hard context boundary when predicted gain is insufficient. It cannot waive that boundary. No default predictor or idle-time scheduling is installed. Actual GPU calibration and real task evaluation are required.
