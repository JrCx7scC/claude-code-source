/**
 * Verification Middleware — orchestrator
 *
 * `runVerificationPipeline` is the single entry point called from `queryLoop`
 * in `src/query.ts` after `assistantMessages` are fully populated and before
 * the loop hands the response to the user.
 *
 * Design commitments:
 * 1. Domain-agnostic. No hard-coded keywords, no per-case rules. All decisions
 *    are made by small LLM stages driven by the prompts in
 *    `verificationPrompts.ts`.
 * 2. Fail-open. Any stage error → return `shouldRetry: false` and let the
 *    original assistant output through. This middleware must NEVER stall a
 *    response because verification broke.
 * 3. Budget-safe. Bounded number of claims per turn, bounded number of tool
 *    calls per verification pass, bounded retries per turn (enforced by
 *    caller via State.verificationRetries).
 * 4. Reuses Claude Code's existing "cheap LLM" (Haiku) rather than the main
 *    model, so the extra cost is dominated by tool I/O, not extra tokens.
 */

import type { AssistantMessage } from '../types/message.js'
import type { Tool, ToolUseContext } from '../Tool.js'
import { asSystemPrompt } from '../utils/systemPromptType.js'
import { queryHaiku } from '../services/api/claude.js'
import { logError } from '../utils/log.js'

import {
  ANALYZE_VERIFIABILITY_SYSTEM_PROMPT,
  COMPARE_SYSTEM_PROMPT,
  EXTRACT_CLAIMS_SYSTEM_PROMPT,
  ROUTE_VERIFICATION_SYSTEM_PROMPT,
  SYNTHESIZE_SYSTEM_PROMPT,
  buildAnalyzeVerifiabilityUserPrompt,
  buildCompareUserPrompt,
  buildExtractClaimsUserPrompt,
  buildRouteVerificationUserPrompt,
  buildSynthesizeUserPrompt,
} from './verificationPrompts.js'

import type {
  CheapLLMCallFn,
  Claim,
  Evidence,
  RouteDecision,
  ToolInvokerFn,
  ToolSpec,
  VerifiabilityAnalysis,
  Verdict,
  VerificationOutcome,
} from './verificationTypes.js'

// -----------------------------------------------------------------------------
// Public entry point
// -----------------------------------------------------------------------------

const DEFAULT_MAX_CLAIMS = 12
const DEFAULT_MAX_TOOL_CALLS = 6
const DEFAULT_TOOL_TIMEOUT_MS = 20_000

export interface RunVerificationOpts {
  assistantMessages: AssistantMessage[]
  /** The user's original question — used by Stage 2 to reason about "derivable from input". */
  originalUserInput: string
  /** Cheap LLM adapter. Defaults to `queryHaiku`. */
  cheapLLM?: CheapLLMCallFn
  /** Tool executor. Bound to the current ToolUseContext by the caller. */
  toolInvoker: ToolInvokerFn
  /** Tools available for routing. Populated from `toolUseContext.options.tools`. */
  availableTools: ToolSpec[]
  signal: AbortSignal
  /** Optional budget knobs. */
  maxClaims?: number
  maxToolCalls?: number
}

/**
 * Run the full 7-stage verification pipeline against a single assistant turn's
 * output. Never throws; on any internal failure returns
 * `{ shouldRetry: false, ... }` with the error captured in diagnostics.
 */
export async function runVerificationPipeline(
  opts: RunVerificationOpts,
): Promise<VerificationOutcome> {
  const started = Date.now()
  const cheapLLM = opts.cheapLLM ?? defaultCheapLLM
  const maxClaims = opts.maxClaims ?? DEFAULT_MAX_CLAIMS
  const maxToolCalls = opts.maxToolCalls ?? DEFAULT_MAX_TOOL_CALLS

  const empty: VerificationOutcome = {
    shouldRetry: false,
    claims: [],
    analyses: [],
    routes: [],
    evidences: [],
    verdicts: [],
    diagnostics: {
      extracted: 0,
      needing_verification: 0,
      routed: 0,
      verified: 0,
      contradicted: 0,
      inconclusive: 0,
      total_ms: 0,
    },
  }

  try {
    const assistantText = flattenAssistantMessages(opts.assistantMessages)
    console.error(
      '[verify] pipeline start: msgs=%d textLen=%d originalInputLen=%d tools=%d',
      opts.assistantMessages?.length ?? 0,
      assistantText?.length ?? 0,
      opts.originalUserInput?.length ?? 0,
      opts.availableTools?.length ?? 0,
    )
    if (!assistantText || assistantText.trim().length < 40) {
      console.error('[verify] early-exit: assistantText < 40 chars')
      empty.diagnostics.total_ms = Date.now() - started
      return empty
    }

    // Stage 1 — Claim Extraction
    const claims = (
      await runStageJSON<{ claims: Claim[] }>({
        cheapLLM,
        signal: opts.signal,
        systemPrompt: EXTRACT_CLAIMS_SYSTEM_PROMPT,
        userPrompt: buildExtractClaimsUserPrompt(assistantText),
        fallback: { claims: [] },
      })
    ).claims.slice(0, maxClaims)
    console.error('[verify] stage1 claims=%d', claims.length)

    if (claims.length === 0) {
      console.error('[verify] early-exit: Stage 1 returned 0 claims')
      empty.diagnostics.total_ms = Date.now() - started
      return empty
    }

    // Stage 2 — Verifiability Analysis
    const analyses = (
      await runStageJSON<{ analyses: VerifiabilityAnalysis[] }>({
        cheapLLM,
        signal: opts.signal,
        systemPrompt: ANALYZE_VERIFIABILITY_SYSTEM_PROMPT,
        userPrompt: buildAnalyzeVerifiabilityUserPrompt(
          opts.originalUserInput,
          JSON.stringify({ claims }, null, 2),
        ),
        fallback: { analyses: [] },
      })
    ).analyses
    const analysesById = new Map(analyses.map(a => [a.id, a]))

    const needingVerification = claims.filter(c => {
      const a = analysesById.get(c.id)
      return a && !a.derivable_from_input
    })

    if (needingVerification.length === 0) {
      // Everything derivable from input; nothing to verify.
      return finalize(empty, {
        claims,
        analyses,
        started,
      })
    }

    // Stage 3 — Source Routing
    const claimsForRouter = needingVerification.map(c => ({
      claim: c,
      analysis: analysesById.get(c.id)!,
    }))
    const rawRoutes = (
      await runStageJSON<{ routes: RouteDecision[] }>({
        cheapLLM,
        signal: opts.signal,
        systemPrompt: ROUTE_VERIFICATION_SYSTEM_PROMPT,
        userPrompt: buildRouteVerificationUserPrompt(
          JSON.stringify(claimsForRouter, null, 2),
          JSON.stringify(opts.availableTools, null, 2),
        ),
        fallback: { routes: [] },
      })
    ).routes

    // Code-level coverage guarantee: exactly one route entry per needing-
    // verification claim. Stage 3's LLM frequently over-dedupes (e.g. "all
    // 12 claims describe the same file, one Read is enough") and silently
    // omits 80% of the claims from its output. Those claims then never
    // reach Stage 4/5 and always fall back to raw INCONCLUSIVE, which
    // prevents the escalation rule from firing predictably. We enforce
    // full coverage here, filling any missing claim id with a null-tool
    // placeholder so it still flows through Stage 5 and is subject to
    // escalation on the same footing as every other needing claim.
    const rawRoutesById = new Map(rawRoutes.map(r => [r.id, r]))
    const routes: RouteDecision[] = needingVerification.map(c => {
      const existing = rawRoutesById.get(c.id)
      if (existing) return existing
      return {
        id: c.id,
        tool_name: null,
        params: {},
        query_summary:
          '[auto-filled: LLM router omitted this claim; treating as no tool available]',
      }
    })

    // If a route references a tool the caller does not actually have,
    // degrade it to tool_name=null rather than dropping it, so the claim
    // still receives an INCONCLUSIVE verdict downstream and remains
    // eligible for escalation.
    const validToolNames = new Set(opts.availableTools.map(t => t.name))
    for (const r of routes) {
      if (r.tool_name !== null && !validToolNames.has(r.tool_name)) {
        r.query_summary =
          (r.query_summary ?? '') +
          ` [tool_name "${r.tool_name}" not in availableTools; coerced to null]`
        r.tool_name = null
        r.params = {}
      }
    }

    // The maxToolCalls budget applies to REAL invocations only. Null-tool
    // placeholders cost 0 tool calls and 0 latency, so they must not
    // consume the budget.
    const routableRoutes = routes
      .filter(r => r.tool_name !== null)
      .slice(0, maxToolCalls)

    // Stage 4 — Verification I/O (parallel)
    const evidences: Evidence[] = await Promise.all(
      routableRoutes.map(r =>
        invokeToolSafely(
          opts.toolInvoker,
          r,
          opts.signal,
          DEFAULT_TOOL_TIMEOUT_MS,
        ),
      ),
    )

    // Stage 5 — Semantic Compare
    const compareInput = routableRoutes.map(r => {
      const claim = claims.find(c => c.id === r.id)
      const evidence = evidences.find(e => e.id === r.id)
      return { claim, evidence }
    })
    const verdicts = (
      await runStageJSON<{ verdicts: Verdict[] }>({
        cheapLLM,
        signal: opts.signal,
        systemPrompt: COMPARE_SYSTEM_PROMPT,
        userPrompt: buildCompareUserPrompt(
          JSON.stringify(compareInput, null, 2),
        ),
        fallback: { verdicts: [] },
      })
    ).verdicts

    // For any claim needing verification that never got a verdict (no tool /
    // tool failed), synthesize an INCONCLUSIVE verdict so the model still
    // sees it in the constraint message.
    const verdictById = new Map(verdicts.map(v => [v.id, v]))
    for (const c of needingVerification) {
      if (!verdictById.has(c.id)) {
        verdicts.push({
          id: c.id,
          verdict: 'INCONCLUSIVE',
          reasoning:
            'No available tool could verify this claim, or the tool returned no useful evidence.',
        })
      }
    }

    const contradicted = verdicts.filter(v => v.verdict === 'CONTRADICTED')
    const inconclusive = verdicts.filter(v => v.verdict === 'INCONCLUSIVE')

    // Escalation rule: a flat (non-hedged) load-bearing claim that the model
    // asserted but no evidence supports should be treated as retry-worthy,
    // not silently released. Compare-stage prompt already tries to emit
    // CONTRADICTED for these; this is a safety net for when Haiku still
    // returns INCONCLUSIVE for them. We only escalate claims that Stage 2
    // marked as needing external verification (derivable_from_input=false)
    // AND that were extracted with empty confidence_wording.
    const claimById = new Map(claims.map(c => [c.id, c]))
    const analysisById2 = new Map(analyses.map(a => [a.id, a]))
    const escalated: Verdict[] = []
    for (const v of inconclusive) {
      const c = claimById.get(v.id)
      const a = analysisById2.get(v.id)
      const isFlat = !c?.confidence_wording || c.confidence_wording.trim() === ''
      const needsExt = a && !a.derivable_from_input
      if (isFlat && needsExt) {
        escalated.push({
          ...v,
          verdict: 'CONTRADICTED',
          corrected_fact:
            v.corrected_fact ??
            'No authoritative source supports this flat causal/counterfactual claim; the model must retract or hedge.',
          reasoning:
            (v.reasoning ?? '') +
            ' [escalated: flat unsupported load-bearing claim]',
        })
      }
    }
    // Rewrite verdicts array: replace escalated items in-place, keep others.
    const escalatedIds = new Set(escalated.map(v => v.id))
    for (let i = 0; i < verdicts.length; i++) {
      if (escalatedIds.has(verdicts[i].id) && verdicts[i].verdict === 'INCONCLUSIVE') {
        verdicts[i] = escalated.find(e => e.id === verdicts[i].id)!
      }
    }
    const contradictedFinal = verdicts.filter(v => v.verdict === 'CONTRADICTED')
    const inconclusiveFinal = verdicts.filter(v => v.verdict === 'INCONCLUSIVE')

    if (contradictedFinal.length === 0 && inconclusiveFinal.length === 0) {
      // All claims confirmed — release the model's output as-is.
      return finalize(
        {
          ...empty,
          shouldRetry: false,
          claims,
          analyses,
          routes,
          evidences,
          verdicts,
        },
        { claims, analyses, started, routes, evidences, verdicts },
      )
    }

    // Stage 6 — Constraint Synthesis
    const contradictedPairs = contradictedFinal.map(v => ({
      verdict: v,
      claim: claims.find(c => c.id === v.id),
    }))
    const inconclusivePairs = inconclusiveFinal.map(v => ({
      verdict: v,
      claim: claims.find(c => c.id === v.id),
    }))

    let constraintMessage: string | undefined
    try {
      constraintMessage = await cheapLLM({
        systemPrompt: SYNTHESIZE_SYSTEM_PROMPT,
        userPrompt: buildSynthesizeUserPrompt(
          JSON.stringify(contradictedPairs, null, 2),
          JSON.stringify(inconclusivePairs, null, 2),
        ),
        signal: opts.signal,
      })
    } catch (err) {
      logError(err)
      constraintMessage = buildFallbackConstraint(
        contradictedPairs,
        inconclusivePairs,
      )
    }

    // Stage 7 — Decision
    return finalize(
      {
        shouldRetry: contradictedFinal.length > 0,
        constraintMessage:
          contradictedFinal.length > 0 ? constraintMessage : undefined,
        claims,
        analyses,
        routes,
        evidences,
        verdicts,
        diagnostics: {
          extracted: claims.length,
          needing_verification: needingVerification.length,
          routed: routableRoutes.length,
          verified: verdicts.length,
          contradicted: contradictedFinal.length,
          inconclusive: inconclusiveFinal.length,
          total_ms: 0,
        },
      },
      { claims, analyses, started, routes, evidences, verdicts },
    )
  } catch (err) {
    console.error('[verify] pipeline threw, returning empty. err=', err)
    logError(err)
    empty.diagnostics.total_ms = Date.now() - started
    return empty
  }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

function finalize(
  outcome: VerificationOutcome,
  ctx: {
    claims: Claim[]
    analyses: VerifiabilityAnalysis[]
    started: number
    routes?: RouteDecision[]
    evidences?: Evidence[]
    verdicts?: Verdict[]
  },
): VerificationOutcome {
  const routes = ctx.routes ?? outcome.routes
  const evidences = ctx.evidences ?? outcome.evidences
  const verdicts = ctx.verdicts ?? outcome.verdicts
  const needingVerification = ctx.analyses.filter(
    a => !a.derivable_from_input,
  ).length
  return {
    ...outcome,
    claims: ctx.claims,
    analyses: ctx.analyses,
    routes,
    evidences,
    verdicts,
    diagnostics: {
      extracted: ctx.claims.length,
      needing_verification: needingVerification,
      routed: routes.length,
      verified: verdicts.length,
      contradicted: verdicts.filter(v => v.verdict === 'CONTRADICTED').length,
      inconclusive: verdicts.filter(v => v.verdict === 'INCONCLUSIVE').length,
      total_ms: Date.now() - ctx.started,
    },
  }
}

/**
 * Flatten an AssistantMessage[] into a single string containing both `thinking`
 * and `text` blocks. Both matter: the JSONL we studied showed the erroneous
 * knowledge appearing inside a `thinking` block *and* then getting restated
 * in the final `text` block. Verifying only the visible text would miss the
 * mistaken belief that actually drove the reasoning.
 */
function flattenAssistantMessages(msgs: AssistantMessage[]): string {
  const chunks: string[] = []
  for (const m of msgs) {
    const content = m?.message?.content ?? []
    for (const block of content) {
      if (block.type === 'thinking' && 'thinking' in block) {
        chunks.push(`<thinking>\n${block.thinking}\n</thinking>`)
      } else if (block.type === 'text' && 'text' in block) {
        chunks.push(block.text)
      }
    }
  }
  return chunks.join('\n\n')
}

interface RunStageParams<T> {
  cheapLLM: CheapLLMCallFn
  signal: AbortSignal
  systemPrompt: string
  userPrompt: string
  fallback: T
}

async function runStageJSON<T>(params: RunStageParams<T>): Promise<T> {
  try {
    const raw = await params.cheapLLM({
      systemPrompt: params.systemPrompt,
      userPrompt: params.userPrompt,
      signal: params.signal,
    })
    return parseJSONLoose<T>(raw) ?? params.fallback
  } catch (err) {
    logError(err)
    return params.fallback
  }
}

/**
 * Best-effort JSON parse. Cheap models sometimes wrap JSON in ``` fences or
 * add a trailing sentence; we strip both before parsing.
 */
function parseJSONLoose<T>(raw: string): T | null {
  if (!raw) return null
  const trimmed = raw.trim()
  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i)
  const candidate = fenceMatch ? fenceMatch[1] : trimmed
  // Attempt straight parse first.
  try {
    return JSON.parse(candidate) as T
  } catch {
    // Fallback: find the first '{' and last '}'.
    const first = candidate.indexOf('{')
    const last = candidate.lastIndexOf('}')
    if (first >= 0 && last > first) {
      try {
        return JSON.parse(candidate.slice(first, last + 1)) as T
      } catch {
        return null
      }
    }
    return null
  }
}

async function invokeToolSafely(
  invoke: ToolInvokerFn,
  route: RouteDecision,
  signal: AbortSignal,
  timeoutMs: number,
): Promise<Evidence> {
  const started = Date.now()
  const timeout = new Promise<Evidence>(resolve =>
    setTimeout(() => {
      resolve({
        id: route.id,
        tool_name: route.tool_name ?? '',
        params: route.params,
        output: '',
        error: `timeout after ${timeoutMs}ms`,
        latency_ms: Date.now() - started,
      })
    }, timeoutMs),
  )
  const call = (async (): Promise<Evidence> => {
    try {
      const { output, error } = await invoke(route.tool_name!, route.params)
      return {
        id: route.id,
        tool_name: route.tool_name!,
        params: route.params,
        output: truncate(output, 4000),
        error,
        latency_ms: Date.now() - started,
      }
    } catch (err) {
      return {
        id: route.id,
        tool_name: route.tool_name ?? '',
        params: route.params,
        output: '',
        error: err instanceof Error ? err.message : String(err),
        latency_ms: Date.now() - started,
      }
    }
  })()

  // Race, but also respect the outer AbortSignal.
  if (signal.aborted) {
    return {
      id: route.id,
      tool_name: route.tool_name ?? '',
      params: route.params,
      output: '',
      error: 'aborted',
    }
  }
  return Promise.race([call, timeout])
}

function truncate(s: string, n: number): string {
  if (!s) return ''
  if (s.length <= n) return s
  return s.slice(0, n) + `…[${s.length - n} more chars truncated]`
}

/** Fallback constraint synthesis when the LLM stage fails. */
function buildFallbackConstraint(
  contradictedPairs: Array<{ verdict: Verdict; claim?: Claim }>,
  inconclusivePairs: Array<{ verdict: Verdict; claim?: Claim }>,
): string {
  const lines: string[] = ['[VERIFICATION_CONSTRAINT]']
  if (contradictedPairs.length > 0) {
    lines.push(
      'Your previous answer contained factual errors. Retract them and rewrite:',
    )
    for (const { verdict, claim } of contradictedPairs) {
      lines.push(
        `- Wrong claim: "${(claim?.text ?? '').trim()}"\n  Corrected: ${verdict.corrected_fact ?? '(evidence shows this claim is false)'}`,
      )
    }
  }
  if (inconclusivePairs.length > 0) {
    lines.push(
      'The following claims could not be verified. Downgrade them to hedges ("possibly", "one hypothesis is…") or drop them:',
    )
    for (const { claim } of inconclusivePairs) {
      lines.push(`- "${(claim?.text ?? '').trim()}"`)
    }
  }
  lines.push(
    'Re-analyze the user\'s original question WITHOUT the wrong claims. Do not restate them. Say "insufficient evidence" instead of guessing when you cannot verify a fact.',
  )
  return lines.join('\n')
}

// -----------------------------------------------------------------------------
// Default adapters (Claude Code specific)
// -----------------------------------------------------------------------------

/**
 * Default cheap-LLM adapter wrapping `queryHaiku` — the exact same call
 * pattern Claude Code already uses for tool-use summaries. Reusing Haiku
 * keeps the extra cost of verification bounded and predictable.
 */
const defaultCheapLLM: CheapLLMCallFn = async ({
  systemPrompt,
  userPrompt,
  signal,
}) => {
  const response = await queryHaiku({
    systemPrompt: asSystemPrompt([systemPrompt]),
    userPrompt,
    signal,
    options: {
      querySource: 'verification_agent',
      enablePromptCaching: true,
      agents: [],
      isNonInteractiveSession: false,
      hasAppendSystemPrompt: false,
      mcpTools: [],
    },
  })
  return response.message.content
    .filter(b => b.type === 'text')
    .map(b => (b.type === 'text' ? b.text : ''))
    .join('')
    .trim()
}

/**
 * Build the ToolSpec[] fed into the Router stage from the real Tool[] in
 * `toolUseContext.options.tools`. We deliberately expose only a name + a
 * one-line hint; the model does not need the full JSON Schema and would
 * hallucinate arguments against it anyway.
 */
export function toolSpecsFromTools(tools: readonly Tool[]): ToolSpec[] {
  return tools
    .filter(t => t.isEnabled())
    .map(t => ({
      name: t.name,
      purpose: t.searchHint ?? t.name,
      input_hint: describeInputHint(t),
    }))
}

function describeInputHint(t: Tool): string {
  // Try to guess a compact hint from the input schema without pulling in Zod
  // introspection here. Downstream Router is instructed to always emit a
  // `params` object; whatever the tool needs, the caller adapter maps it.
  if (t.name === 'WebSearch') return '{ "query": "<short natural language>" }'
  if (t.name === 'WebFetch') return '{ "url": "<https URL>", "prompt": "<what to extract>" }'
  return '{ ... tool-specific args ... }'
}

/**
 * Build the ToolInvokerFn bound to a specific ToolUseContext + parent message.
 * Handles the mismatch between the verification pipeline's simple
 * `(name, params) => Promise<string>` interface and Claude Code's real
 * `Tool.call(...)` signature.
 */
export function makeToolInvoker(
  tools: readonly Tool[],
  ctx: ToolUseContext,
  parentMessage: AssistantMessage,
  canUseTool: Parameters<Tool['call']>[2],
): ToolInvokerFn {
  const byName = new Map(tools.map(t => [t.name, t]))
  return async (name, params) => {
    const tool = byName.get(name)
    if (!tool) return { output: '', error: `unknown tool ${name}` }
    try {
      const result = await tool.call(
        params as never,
        ctx,
        canUseTool,
        parentMessage,
      )
      // ToolResult<Output> has `.data` (raw) and `.resultForAssistant`
      // (assistant-facing). We prefer the latter for LLM comparison.
      const anyResult = result as unknown as {
        resultForAssistant?: unknown
        data?: unknown
      }
      const raw = anyResult.resultForAssistant ?? anyResult.data ?? result
      return {
        output:
          typeof raw === 'string' ? raw : JSON.stringify(raw, safeStringify, 2),
      }
    } catch (err) {
      return {
        output: '',
        error: err instanceof Error ? err.message : String(err),
      }
    }
  }
}

function safeStringify(_key: string, value: unknown) {
  if (value instanceof Error) return { name: value.name, message: value.message }
  if (typeof value === 'bigint') return value.toString()
  return value
}
