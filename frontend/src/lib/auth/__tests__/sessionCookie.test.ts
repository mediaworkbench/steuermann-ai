/** @jest-environment node */
import { NextRequest } from "next/server";
import { getSessionCookieOptions } from "@/lib/auth/session";

jest.mock("jose/jwt/sign", () => ({ SignJWT: jest.fn() }));
jest.mock("jose/jwt/verify", () => ({ jwtVerify: jest.fn() }));

// Browsers drop `secure` cookies on plain HTTP pages, except on localhost.
test.each([
  ["plain http from another device", "http://192.168.1.10:3000", { origin: "http://192.168.1.10:3000", "x-forwarded-proto": "http" }, false],
  ["https", "https://app.example", {}, true],
  ["https ended by a proxy", "http://nextjs:3000", { "x-forwarded-proto": "https,http" }, true],
  ["https ended by a proxy that doesn't say so", "http://nextjs:3000", { origin: "https://app.example", "x-forwarded-proto": "http" }, true],
])("%s", (_name, base, headers, secure) => {
  const request = new NextRequest(`${base}/api/auth/login`, { method: "POST", headers: headers as Record<string, string> });
  expect(getSessionCookieOptions(request)).toMatchObject({ httpOnly: true, sameSite: "lax", secure });
  expect(getSessionCookieOptions(request, 0).maxAge).toBe(0);
});
