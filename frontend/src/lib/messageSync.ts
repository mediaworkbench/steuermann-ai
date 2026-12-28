import type { Message, PersistedMessage } from "./types";

export interface SyncResult {
  messages: Message[];
  /** The saved chat has newer messages that are not on screen (another tab or device). */
  continuedElsewhere: boolean;
}

function turnOf(row: PersistedMessage): string | undefined {
  const turnId = row.metadata?.turn_id;
  return typeof turnId === "string" ? turnId : undefined;
}

/**
 * Matches the messages on screen with the saved ones.
 *
 * Regenerate and Edit delete everything from a saved id on, so an id is only ever taken
 * from the row of the same turn, never guessed from the position in the list. When the
 * chat was continued elsewhere the saved messages are shown, followed by what is only
 * here so far.
 */
export function syncWithSaved(
  shown: Message[],
  saved: PersistedMessage[],
  toUi: (row: PersistedMessage) => Message,
): SyncResult {
  let changed = false;
  const matched = shown.map((message) => {
    if (message.persistedId != null || !message.turnId) return message;
    const row = saved.find((r) => r.role === message.role && turnOf(r) === message.turnId);
    if (!row) return message;
    changed = true;
    return { ...message, persistedId: row.id };
  });

  const ids = new Set(matched.flatMap((m) => m.persistedId ?? []));
  const turns = new Set(matched.flatMap((m) => m.turnId ?? []));
  // Older rows can be missing on screen for good reason: a long chat loads only its end.
  const oldestShown = ids.size > 0 ? Math.min(...ids) : -Infinity;
  const continuedElsewhere = saved.some((row) => {
    const turn = turnOf(row);
    return row.id > oldestShown && !ids.has(row.id) && !(turn && turns.has(turn));
  });

  if (!continuedElsewhere) return { messages: changed ? matched : shown, continuedElsewhere };
  // Rows from before the saved page, loaded with "show earlier messages", stay as long as
  // the page continues them without a gap.
  const first = saved[0]?.id;
  const earlier = ids.has(first) ? matched.slice(0, matched.findIndex((m) => m.persistedId === first)) : [];
  return {
    messages: [...earlier, ...saved.map(toUi), ...matched.filter((m) => m.persistedId == null)],
    continuedElsewhere,
  };
}
