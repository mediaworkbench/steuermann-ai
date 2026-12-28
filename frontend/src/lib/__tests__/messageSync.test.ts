import { syncWithSaved } from "@/lib/messageSync";
import type { Message, PersistedMessage } from "@/lib/types";

const row = (id: number, role: "user" | "assistant", turn?: string) =>
  ({ id, role, content: `saved ${id}`, metadata: turn ? { turn_id: turn } : {} }) as unknown as PersistedMessage;
const toUi = (r: PersistedMessage) => ({ role: r.role, content: r.content, persistedId: r.id }) as Message;
const ids = (messages: Message[]) => messages.map((m) => m.persistedId);

test("takes ids only from the rows of the same turn", () => {
  const shown: Message[] = [
    { role: "user", content: "q", persistedId: 1 },
    { role: "assistant", content: "a", persistedId: 2 },
    { role: "user", content: "new", turnId: "t" },
    { role: "assistant", content: "new answer", turnId: "t" },
  ];
  const result = syncWithSaved(shown, [row(1, "user"), row(2, "assistant"), row(3, "user", "t"), row(4, "assistant", "t")], toUi);
  expect(result.continuedElsewhere).toBe(false);
  expect(ids(result.messages)).toEqual([1, 2, 3, 4]);
  expect(result.messages[3].content).toBe("new answer");
});

test("leaves a message without a saved row alone", () => {
  const shown: Message[] = [{ role: "user", content: "q", persistedId: 1 }, { role: "user", content: "new", turnId: "t" }];
  const result = syncWithSaved(shown, [row(1, "user")], toUi);
  expect(result.messages).toBe(shown);
  expect(result.continuedElsewhere).toBe(false);
});

test("shows messages added elsewhere and keeps what is only here so far", () => {
  const shown: Message[] = [
    { role: "user", content: "q", persistedId: 1 },
    { role: "user", content: "still sending", turnId: "t" },
  ];
  const result = syncWithSaved(shown, [row(1, "user"), row(2, "assistant", "x")], toUi);
  expect(result.continuedElsewhere).toBe(true);
  expect(result.messages.map((m) => m.content)).toEqual(["saved 1", "saved 2", "still sending"]);
});

test("older rows a long chat did not load, and a partial answer of a shown turn, are not news", () => {
  const shown: Message[] = [{ role: "user", content: "q", persistedId: 10, turnId: "t" }];
  const saved = [row(8, "user"), row(9, "assistant"), row(10, "user", "t"), row(11, "assistant", "t")];
  expect(syncWithSaved(shown, saved, toUi)).toEqual({ messages: shown, continuedElsewhere: false });
});

test("earlier messages stay on screen while the newest page continues them", () => {
  const shown: Message[] = [1, 2, 3].map((id) => ({ role: "user", content: `q${id}`, persistedId: id }));
  const page = [row(3, "user"), row(4, "assistant", "x")];
  expect(ids(syncWithSaved(shown, page, toUi).messages)).toEqual([1, 2, 3, 4]);
  // With a gap in between only the page is shown.
  expect(ids(syncWithSaved(shown, [row(8, "user"), row(9, "assistant")], toUi).messages)).toEqual([8, 9]);
});
