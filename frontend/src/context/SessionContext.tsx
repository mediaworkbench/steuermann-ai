"use client";

import { createContext, useContext, useEffect, useState } from "react";
import type { UserRole } from "@/lib/auth/session";
import { UNAUTHORIZED_EVENT } from "@/lib/apiFetch";
import { hardNavigate } from "@/lib/navigation";

const VALID_ROLES: readonly UserRole[] = ["user", "researcher", "administrator"];

function normalizeRole(value: unknown): UserRole {
  return VALID_ROLES.includes(value as UserRole) ? (value as UserRole) : "user";
}

export interface CurrentUser {
  userId: string;
  username: string;
  displayName: string;
  email: string;
  role: UserRole;
  mustChangePassword: boolean;
}

interface SessionContextValue extends CurrentUser {
  loading: boolean;
  isAdmin: boolean;
  canAccessRag: boolean;
}

const EMPTY: CurrentUser = {
  userId: "",
  username: "",
  displayName: "",
  email: "",
  role: "user",
  mustChangePassword: false,
};

/** Go to the login page, returning to the current page afterwards. */
function redirectToLogin() {
  const { pathname, search } = window.location;
  const next = `${pathname}${search}`;
  hardNavigate(next === "/" ? "/login" : `/login?next=${encodeURIComponent(next)}`);
}

const SessionContext = createContext<SessionContextValue>({
  ...EMPTY,
  loading: true,
  isAdmin: false,
  canAccessRag: false,
});

/**
 * Single source of client-side identity + role, fed by `GET /api/auth/session`
 * (which returns the dev-bypass identity when auth is disabled, so this works in both
 * modes). Render is gated until the session resolves so every child sees a stable
 * identity and role — no flash of the wrong nav and no API calls with an undefined id.
 */
export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<CurrentUser>(EMPTY);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    let redirecting = false;
    let checking = false;

    // No user while auth is on means the session ended: signed out, expired or revoked.
    // Outside the login page that always leads to the login page — also on first load,
    // because Back after signing out shows a cached page the middleware never saw.
    async function refresh(initial: boolean) {
      if (checking || redirecting) return;
      checking = true;
      try {
        const res = await fetch("/api/auth/session", { cache: "no-store" });
        const data = (await res.json()) as {
          enabled?: boolean;
          user?: Partial<CurrentUser> | null;
        };
        if (cancelled) return;
        const u = data?.user;
        if (u && u.userId) {
          setUser({
            userId: u.userId,
            username: u.username ?? u.userId,
            displayName: u.displayName ?? u.username ?? u.userId,
            email: u.email ?? "",
            role: normalizeRole(u.role),
            mustChangePassword: Boolean(u.mustChangePassword),
          });
        } else if (data?.enabled && !window.location.pathname.startsWith("/login")) {
          redirecting = true;
          redirectToLogin();
        }
      } catch {
        /* leave state as-is; middleware handles unauthenticated page loads */
      } finally {
        checking = false;
        // Keep the shell hidden while the browser is on its way to the login page.
        if (!cancelled && initial && !redirecting) setLoading(false);
      }
    }

    refresh(true);

    // Re-validate when the tab regains focus so role changes / revocations propagate
    // without a full reload.
    const onVisible = () => {
      if (document.visibilityState === "visible") refresh(false);
    };
    // The browser may restore the whole page from memory on Back, without a new load.
    const onPageShow = (event: PageTransitionEvent) => {
      if (event.persisted) refresh(false);
    };
    const onUnauthorized = () => refresh(false);
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("pageshow", onPageShow);
    window.addEventListener(UNAUTHORIZED_EVENT, onUnauthorized);

    return () => {
      cancelled = true;
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("pageshow", onPageShow);
      window.removeEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    };
  }, []);

  if (loading) {
    return (
      <div
        className="flex min-h-screen items-center justify-center bg-background"
        role="status"
        aria-live="polite"
      >
        <span className="text-sm text-muted-foreground">Loading…</span>
      </div>
    );
  }

  const value: SessionContextValue = {
    ...user,
    loading,
    isAdmin: user.role === "administrator",
    canAccessRag: user.role === "researcher" || user.role === "administrator",
  };

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession(): SessionContextValue {
  return useContext(SessionContext);
}

export function useCurrentUser(): CurrentUser {
  const { userId, username, displayName, email, role, mustChangePassword } =
    useContext(SessionContext);
  return { userId, username, displayName, email, role, mustChangePassword };
}
