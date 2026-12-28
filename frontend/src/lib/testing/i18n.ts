import { messages, type Locale } from "@/i18n/messages";

function translator(locale: Locale) {
  return (key: string, vars: Record<string, string | number> = {}): string => {
    const text = key
      .split(".")
      .reduce<unknown>((node, part) => (node as Record<string, unknown> | undefined)?.[part], messages[locale]);
    if (typeof text !== "string") return key;
    return text.replace(/\{(\w+)\}/g, (match, name: string) => String(vars[name] ?? match));
  };
}

const formatters = {
  formatTime: () => "12:00",
  formatNumber: (value: number) => String(value),
  formatRelativeTime: () => "now",
};

/** `useI18n` stand-ins for tests, with the real texts and stable function identities. */
export const testI18n = {
  en: { locale: "en", t: translator("en"), ...formatters },
  de: { locale: "de", t: translator("de"), ...formatters },
};
