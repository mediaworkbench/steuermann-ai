/** Limits of a chat request, checked before sending. Same values as in the backend
 *  (`backend/routers/chat.py`, `backend/attachments.py`; compared by tests/test_request_errors.py). */
export const MAX_MESSAGE_CHARS = 32000;
export const MAX_CHAT_ATTACHMENTS = 20;

/** Length as the server counts it: without outer spaces, an emoji is one character. */
export function messageLength(text: string): number {
  return Array.from(text.trim()).length;
}
