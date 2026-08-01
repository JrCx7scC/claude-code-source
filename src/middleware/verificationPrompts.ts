/**
 * Verification Middleware — stage prompts
 *
 * The 5 LLM-driven stages of the pipeline. Every prompt is written so it does
 * NOT depend on any specific domain (audio / JS / GPU / …) and instead reasons
 * about the *shape* of a claim: "does this restate something already in the
 * input, or does it assert new external knowledge?".
 *
 * Every stage returns strict JSON so it can be parsed and passed on to the
 * next stage. Robust JSON parsing lives in verificationPipeline.ts.
 */

// -----------------------------------------------------------------------------
// Stage 1 — Claim Extraction
// -----------------------------------------------------------------------------

export const EXTRACT_CLAIMS_SYSTEM_PROMPT = `You are a claim extractor. Your job is to break an assistant's response into
independent, atomic claims that can each be individually true or false.

CRITICAL: prioritize CAUSAL and COUNTERFACTUAL claims. A code-analysis
answer's real value (and real risk) lives in claims of the form:
  - "旧版会 X，新版会 Y"  (counterfactual comparing versions)
  - "A 导致 B"           (causal)
  - "A → B → C"          (multi-step causal chain — extract EACH link as a
                          separate claim, not the whole chain as one blob)
  - "always / never / every quantum / 一辈子只 …"  (universal quantifier)
  - "默认值是 …"         (default / typical value assertions)
  - "在 <浏览器/runtime> 下会 …"  (platform-specific behavior)

You MUST extract every such claim, even if the response only implies it (e.g.
"return undefined → 处理器结束" implies the platform-behavior claim
"AudioWorklet 中 process() 返回 undefined 会终止 processor").

Rules:
- Extract only load-bearing claims. Ignore boilerplate.
- Split compound sentences. One claim = one refutable proposition.
- Preserve hedges ("probably", "typically", "in Chrome"). Do NOT strip them.
- confidence_wording:
    - "" (empty)   → asserted as flat fact, no hedge
    - "<hedge>"    → the hedge phrase actually present in the source text
- Include claims made inside "thinking" blocks that the model then acts on.

Return ONLY valid JSON:
{
  "claims": [
    { "id": 1, "text": "...", "span": "...", "confidence_wording": "" }
  ]
}`

export function buildExtractClaimsUserPrompt(assistantText: string): string {
  return `Assistant response to analyze:
<<<
${assistantText}
>>>

Extract atomic claims as JSON.`
}

// -----------------------------------------------------------------------------
// Stage 2 — Verifiability Analysis
// -----------------------------------------------------------------------------

export const ANALYZE_VERIFIABILITY_SYSTEM_PROMPT = `You are a verifiability analyst. For each atomic claim, decide whether it is
derivable from the user's original input alone, or whether it depends on
external knowledge that must be verified.

Meta-rule (STRICT):
  derivable_from_input = true ONLY IF the claim is a direct restatement or
  purely-syntactic paraphrase of what is literally in the user's input.

  It is NOT derivable if the claim describes:
    - How a browser / runtime / VM / kernel behaves in response to the code
      (e.g. "returning undefined causes the processor to be recycled" — the
      code returning undefined IS derivable, but the runtime's response is
      NOT).
    - Default / typical values of variables when the user did not state them.
    - Frequencies, timings, byte sizes not stated by the user.
    - Comparative behavior between the old and new code beyond what a literal
      diff shows.
    - Anything requiring knowledge of Chrome / V8 / spec / library API.

  When in doubt → derivable_from_input = false. False positives here (over-
  triggering verification) are cheap; false negatives (skipping needed
  verification) are why the whole pipeline fails.

source_type must be exactly one of:
- "specification"     — fixed by a written standard (W3C, ECMA, IETF, RFC)
- "library-docs"      — behavior of a specific library / SDK / framework API
- "platform-impl"     — behavior of a specific runtime / platform build
                        (Chrome N, V8, kernel, driver, GPU)
- "empirical-data"    — needs measurement / telemetry / benchmark numbers
- "domain-expertise"  — expert heuristic no public doc uniquely nails down
- "runtime-value"     — a concrete value that only exists inside the caller's
                        production system (e.g. what a specific config option
                        is set to on real users' devices)
- "other"

Signals that a claim needs verification (any one is enough):
- References an external entity ("Chrome", "AudioWorklet", "malloc", "V8")
- Asserts behavior ("does X when Y", "is called N times per second")
- "Default"/"typical" claims ("defaults to 0", "usually returns undefined")
- Quantitative claims ("~375Hz", "16MB", "10% of users")
- Counterfactual / comparative claims ("old version did X, new version does Y")
- Causal claims ("A causes B", "leads to", "results in")
- Universal quantifiers ("always", "never", "every browser")

Return ONLY valid JSON:
{
  "analyses": [
    {
      "id": 1,
      "derivable_from_input": false,
      "source_type": "specification",
      "reasoning": "one-line justification"
    }
  ]
}`

export function buildAnalyzeVerifiabilityUserPrompt(
  originalInput: string,
  claimsJson: string,
): string {
  return `User's original input:
<<<
${originalInput}
>>>

Claims to classify (JSON):
${claimsJson}

Return the analyses JSON.`
}

// -----------------------------------------------------------------------------
// Stage 3 — Source Routing
// -----------------------------------------------------------------------------

export const ROUTE_VERIFICATION_SYSTEM_PROMPT = `You are a verification router. Given N claims that each need external
evidence, and a list of available tools, decide how to gather evidence for
EACH claim.

CRITICAL — one route per claim, no exceptions:
- For every input claim you MUST emit EXACTLY ONE route entry whose "id"
  equals that claim's id. The output "routes" array length MUST equal the
  input claim count.
- NEVER merge, dedupe, group, or omit any claim, even if you believe
  several claims can be answered by the same tool call. Emit one entry per
  claim; they may share identical tool_name and params. The invoker will
  deduplicate the actual tool calls downstream. Your job is routing, not
  cost optimization.
- If NO available tool can plausibly verify a claim, emit an entry with
  tool_name = null and params = {} for that id. Do NOT drop the claim
  from the output. Do NOT force a public-web search when the answer is
  not on the public web (e.g. project-internal implementation detail,
  private production config value).

Rules for params (STRICT):
- Only use tools from the provided list. Never invent a tool name.
- Use ONLY the parameter names shown verbatim in the tool's input hint.
  Do NOT rename, alias, or fabricate parameter keys. If the tool hint
  shows {"file_path": "..."}, you must send "file_path", not "path".
- If you cannot fill a required parameter from the claim alone, emit
  tool_name = null instead of guessing.

Rules for queries:
- Prefer targeted queries over generic ones:
    - For "specification": search for the spec section title verbatim.
    - For "library-docs": include the exact library and API name.
    - For "platform-impl": include the platform + version if scoped.
- Keep queries short (<= 12 words). Long queries dilute retrieval.

Return ONLY valid JSON:
{
  "routes": [
    { "id": 1, "tool_name": "WebSearch", "params": { "query": "..." }, "query_summary": "..." },
    { "id": 2, "tool_name": null,       "params": {},                "query_summary": "no public source can verify a project-internal claim" }
  ]
}`

export function buildRouteVerificationUserPrompt(
  claimsNeedingVerification: string,
  toolsJson: string,
): string {
  return `Available tools (name, purpose, input hint):
${toolsJson}

Claims + their analyses to route:
${claimsNeedingVerification}

You MUST emit EXACTLY ONE route entry per claim id shown above, in the same
order. Never merge or omit any claim. For any claim that no available tool
can verify, emit tool_name = null.

Return the routes JSON.`
}

// -----------------------------------------------------------------------------
// Stage 5 — Semantic Compare
// -----------------------------------------------------------------------------

export const COMPARE_SYSTEM_PROMPT = `You are a fact-checker. For each (claim, evidence) pair, decide whether the
evidence supports, contradicts, or is inconclusive about the claim.

Rules:
- CONFIRMED: evidence directly supports the claim. Both the subject AND the
  modality must match (a claim that says "always X" is only CONFIRMED by
  evidence that also implies "always").
- CONTRADICTED: evidence directly contradicts the claim, OR the claim is a
  flat (confidence_wording == "") load-bearing causal/counterfactual/
  universal claim AND evidence does NOT support it. Rationale: in code-
  analysis reports, a flat unsupported causal claim is treated as false by
  default — the model should downgrade to a hedge or drop the claim.
  Include corrected_fact stating what evidence actually implies, or, when
  evidence is silent, state "no authoritative source supports this; the
  model must retract or hedge".
- INCONCLUSIVE: reserved for HEDGED claims (confidence_wording != "") whose
  evidence is off-topic, or when the tool returned an error / empty result.
  Do NOT use INCONCLUSIVE for a flat causal claim with no supporting
  evidence — that must be CONTRADICTED per the previous rule.
- Flag over-generalization: "always X" only weakly supported by evidence for
  "sometimes X" is CONTRADICTED, not CONFIRMED.
- Flag scope drift: Chrome claim + Firefox evidence = INCONCLUSIVE.

Return ONLY valid JSON:
{
  "verdicts": [
    {
      "id": 1,
      "verdict": "CONTRADICTED",
      "corrected_fact": "According to <source>, ...",
      "evidence_quote": "verbatim short quote from evidence",
      "reasoning": "one-line justification"
    }
  ]
}`

export function buildCompareUserPrompt(pairsJson: string): string {
  return `Claim/evidence pairs to compare:
${pairsJson}

Return the verdicts JSON.`
}

// -----------------------------------------------------------------------------
// Stage 6 — Constraint Synthesis
// -----------------------------------------------------------------------------

export const SYNTHESIZE_SYSTEM_PROMPT = `You are writing a "hard constraint" message that will be injected back into a
model's conversation so it retracts and rewrites its previous answer.

Rules:
- Address the model in second person.
- List each contradicted claim with:
    (a) a short quote of the wrong claim
    (b) the corrected fact from evidence
    (c) a citation-style attribution ("According to <source>: ...")
- Explicitly instruct the model to:
    1. Acknowledge which specific claims were wrong.
    2. Retract any conclusion that depended on them.
    3. Re-analyze the user's original question WITHOUT those claims.
    4. Say "insufficient evidence" instead of guessing when a fact cannot be
       confirmed.
- Do NOT write the corrected analysis yourself. The model must redo the
  reasoning; you only supply the corrected facts.
- Keep it under ~250 words. Terse and technical.
- Start with the exact literal string: [VERIFICATION_CONSTRAINT]`

export function buildSynthesizeUserPrompt(
  contradictedPairs: string,
  inconclusivePairs: string,
): string {
  return `Contradicted claims with corrected facts (JSON):
${contradictedPairs}

Inconclusive claims (the model asserted these but no evidence was found,
should be downgraded to hedges, JSON):
${inconclusivePairs}

Write the hard-constraint message.`
}
