/**
 * Helpers for the workspace-document writeback stream.
 *
 * In writeback mode the model replies as two sections (create mode — a new
 * document — may prefix a `FILENAME:` line with the name it chose):
 *
 *   FILENAME: notes.md        (create mode only, optional)
 *   SUMMARY:
 *   <one or two sentences>
 *
 *   DOCUMENT:
 *   <full file content>
 *
 * The chat should show only the SUMMARY while the (potentially long) DOCUMENT
 * body streams, then commit the clean confirmation the backend persisted. This
 * mirrors the backend's `_extract_writeback_summary` regex (tolerant of one or
 * more newlines before `DOCUMENT:`).
 */

export interface WritebackSplit {
  /** Text of the SUMMARY section so far (trimmed). */
  summary: string;
  /** True once the `DOCUMENT:` marker has appeared in the stream. */
  inDocument: boolean;
}

const SUMMARY_START = /SUMMARY:\s*\n?/;
const DOCUMENT_MARKER = /\n+DOCUMENT:\s*\n?/;

/** True when `content` looks like the start of a structured writeback response. */
export function looksLikeWriteback(content: string): boolean {
  return /^\s*(?:FILENAME|SUMMARY):/.test(content ?? "");
}

/**
 * The file name a create-mode stream announced in its leading `FILENAME:` line,
 * once that line is complete (a partial name is never shown). Null otherwise.
 */
export function streamedFilename(content: string): string | null {
  const match = /^\s*FILENAME:[ \t]*([^\n]*)\n/.exec(content ?? "");
  const name = match?.[1].replace(/^[`'"* ]+|[`'"* ]+$/g, "") ?? "";
  return name || null;
}

/** What the compact writeback bubble shows while a save/create streams. */
export interface CompactWriteback {
  mode: "update" | "create";
  /** Target file name; null for a new document whose name isn't known yet. */
  filename: string | null;
}

/**
 * Decide whether the streaming bubble shows the compact writeback view.
 *
 * The backend's `writeback_pending` event is authoritative (it carries the mode,
 * and for a new document the model-chosen name is read from the stream). Without
 * it, a stream that looks like a writeback while a document is open is treated as
 * an update of that document — never as a create, whose name could be wrong.
 */
export function resolveCompactWriteback(params: {
  pending: { mode: "update" | "create"; filename: string | null } | null;
  isStreaming: boolean;
  streamingContent: string;
  activeDocFilename: string | null;
}): CompactWriteback | null {
  const { pending, isStreaming, streamingContent, activeDocFilename } = params;
  if (pending) {
    return {
      mode: pending.mode,
      filename:
        pending.filename ?? (pending.mode === "create" ? streamedFilename(streamingContent) : null),
    };
  }
  if (isStreaming && activeDocFilename && looksLikeWriteback(streamingContent)) {
    return { mode: "update", filename: activeDocFilename };
  }
  return null;
}

/**
 * Split a (possibly partial) writeback stream into its summary and a flag for
 * whether the document body has started. Returns an empty summary when the
 * `SUMMARY:` header has not appeared yet.
 */
export function splitWritebackStream(content: string): WritebackSplit {
  const text = content ?? "";
  const start = SUMMARY_START.exec(text);
  if (!start) return { summary: "", inDocument: false };

  const afterSummary = text.slice(start.index + start[0].length);
  const doc = DOCUMENT_MARKER.exec(afterSummary);
  if (doc) {
    return { summary: afterSummary.slice(0, doc.index).trim(), inDocument: true };
  }
  return { summary: afterSummary.trim(), inDocument: false };
}
