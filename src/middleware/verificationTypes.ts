/**
 * Verification Middleware — types
 *
 * A generic post-model-output verification pipeline. Sits between the model
 * stream ending (`assistantMessages` are complete) and the user seeing the
 * output. Does NOT hard-code any specific domain (Web Audio / WASM / JS etc.);
 * every "is this a knowledge claim that needs external evidence?" decision is
 * delegated to a small LLM stage.
 *
 * Pipeline shape:
 *
 *   Stage 1  Claim Extraction      — pull independent, atomic claims out of the
 *                                    assistant's thinking + text blocks.
 *   Stage 2  Verifiability Analyze — for each claim, decide whether it is
 *                                    derivable from the user's input alone, or
 *                                    needs an external source (spec / docs /
 *                                    implementation / runtime value / …).
 *   Stage 3  Source Routing        — pick which registered tool + params to
 *                                    invoke to fetch that source.
 *   Stage 4  Verification (I/O)    — actually call the tools in parallel.
 *   Stage 5  Semantic Compare      — for each claim, compare it against the
 *                                    retrieved evidence; produce a verdict.
 *   Stage 6  Constraint Synthesis  — if any claim is contradicted, generate a
 *                                    hard-constraint message telling the model
 *                                    what to retract and what the ground truth
 *                                    actually is.
 *   Stage 7  Decision              — return `shouldRetry` + the constraint
 *                                    message; the caller (query.ts) injects it
 *                                    into `state.messages` and `continue`s.
 */

export type ClaimSourceType =
  /** Facts fixed by a written specification / standard (W3C, ECMA, IETF, RFC). */
  | 'specification'
  /** Behavior of a specific library / SDK / framework API. */
  | 'library-docs'
  /** Behavior of a specific runtime / platform implementation (Chrome, V8, kernel). */
  | 'platform-impl'
  /** Numbers, ratios, benchmarks that need empirical data / telemetry. */
  | 'empirical-data'
  /** Expert / domain heuristic that no public doc uniquely nails down. */
  | 'domain-expertise'
  /**
   * A concrete runtime / production value that only exists inside the caller's
   * system (e.g. `processorOptions.maxCount` on real users' devices). Public
   * search tools cannot resolve this; needs telemetry / logs / user input.
   */
  | 'runtime-value'
  | 'other'

/** A single atomic claim extracted from the assistant's output. */
export interface Claim {
  id: number
  /** Verbatim (or minimally-rewritten) claim in natural language. */
  text: string
  /**
   * A short quote or locator from the original message so the caller can
   * surface which sentence a verdict refers to.
   */
  span?: string
  /** Wording that already hedges (e.g. "probably", "likely"). */
  confidence_wording?: string
}

/** Whether a claim is derivable from input alone; if not, what source it needs. */
export interface VerifiabilityAnalysis {
  id: number
  /**
   * True if the claim can be entailed from the user's input + universally-
   * accepted logic (arithmetic, boolean logic, the code snippet the user
   * pasted, etc.). Such claims skip external verification.
   */
  derivable_from_input: boolean
  /**
   * If not derivable, what kind of external source is needed. Used by Stage 3
   * to pick a tool.
   */
  source_type: ClaimSourceType
  /**
   * Short justification, useful for logs / debugging / UI ("why did we search
   * for this?").
   */
  reasoning: string
}

/** Which registered tool should be invoked, with what params. */
export interface RouteDecision {
  id: number
  /**
   * Name of a tool available in `toolUseContext.options.tools`. `null` means
   * no available tool can verify this claim (e.g. runtime-value) — the
   * pipeline will mark the claim INCONCLUSIVE and let downstream synthesis
   * push the model to hedge instead of assert.
   */
  tool_name: string | null
  params: Record<string, unknown>
  /** For diagnostics / UI. */
  query_summary: string
}

/** Raw output of a verification tool call for a claim. */
export interface Evidence {
  id: number
  tool_name: string
  params: Record<string, unknown>
  /** Truncated string form of the tool result. */
  output: string
  error?: string
  latency_ms?: number
}

/** Verdict of comparing a claim against the retrieved evidence. */
export interface Verdict {
  id: number
  verdict: 'CONFIRMED' | 'CONTRADICTED' | 'INCONCLUSIVE'
  /** The corrected fact according to evidence, if the claim is contradicted. */
  corrected_fact?: string
  /** Short quote from evidence supporting the verdict. */
  evidence_quote?: string
  reasoning?: string
}

/** Final decision from the middleware. */
export interface VerificationOutcome {
  shouldRetry: boolean
  /**
   * If shouldRetry, the user-role message content to inject as a hard
   * constraint before re-running the model. Otherwise undefined.
   */
  constraintMessage?: string
  claims: Claim[]
  analyses: VerifiabilityAnalysis[]
  routes: RouteDecision[]
  evidences: Evidence[]
  verdicts: Verdict[]
  diagnostics: {
    extracted: number
    needing_verification: number
    routed: number
    verified: number
    contradicted: number
    inconclusive: number
    total_ms: number
  }
}

/**
 * Signature of the "cheap LLM" used by every stage. Kept minimal so the
 * pipeline can be tested without touching Claude Code's real API layer.
 * The default adapter in verificationPipeline.ts wraps `queryHaiku`.
 */
export type CheapLLMCallFn = (input: {
  systemPrompt: string
  userPrompt: string
  signal: AbortSignal
}) => Promise<string>

/**
 * Signature of the "run a registered tool" adapter. Kept minimal for the
 * same reason — the query.ts hook wires this to real `Tool.call()`.
 */
export type ToolInvokerFn = (
  name: string,
  params: Record<string, unknown>,
) => Promise<{ output: string; error?: string }>

/**
 * Description of a tool the pipeline may route to. Fed into the Router stage
 * so the LLM knows what's available. Deliberately schema-lite: `input_hint`
 * is a one-line free-form string rather than a full JSON schema, because
 * hallucinating params against an over-specified schema wastes turns.
 */
export interface ToolSpec {
  name: string
  purpose: string
  /** e.g. `{ "query": "<free text>" }` for WebSearch. */
  input_hint: string
}
