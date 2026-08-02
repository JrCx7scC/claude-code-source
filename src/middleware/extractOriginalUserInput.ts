/**
 * Walks state.messages backwards and returns the text of the most recent
 * *original* user message — i.e. one that is role='user' and NOT flagged as
 * meta (system-injected recovery / hook / verification constraint messages).
 *
 * Used by the verification middleware so Stage 2 can decide "is this claim
 * derivable from the user's actual question?" against the real user input,
 * not against an internally-generated recovery prompt.
 */

import type { Message } from '../types/message.js'

export function extractOriginalUserInput(
  messages: readonly Message[],
): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (m.type !== 'user') continue
    // Skip anything the harness marked as meta (recovery prompts, hook
    // blockers, our own verification constraint injection).
    if ((m as unknown as { isMeta?: boolean }).isMeta) continue
    const text = extractTextFromUserMessage(m)
    if (text.trim().length > 0) return text
  }
  return ''
}

function extractTextFromUserMessage(m: Message): string {
  const content = (m as unknown as { message?: { content?: unknown } })
    .message?.content
  if (!content) return ''
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return ''
  const parts: string[] = []
  for (const block of content as Array<
    { type: string; text?: string; content?: unknown }
  >) {
    if (block.type === 'text' && typeof block.text === 'string') {
      parts.push(block.text)
    }
    // tool_result blocks may echo prior model text; ignore.
  }
  return parts.join('\n')
}
