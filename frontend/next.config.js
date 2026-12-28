// Limits what other sites and injected markup can do with the app. script-src and img-src are
// left open: Next.js uses inline scripts, and answers may show images from the web.
const securityHeaders = [
  {
    key: "Content-Security-Policy",
    value: "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'",
  },
  { key: "X-Frame-Options", value: "DENY" },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
];

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  async headers() {
    return [{ source: "/:path*", headers: securityHeaders }];
  },
  outputFileTracingRoot: __dirname,
  // TanStack Table v9 ships ESM only. Listing it here also makes next/jest transform it
  // (Jest runs CommonJS); the production build bundles ESM either way.
  transpilePackages: ["@tanstack/react-table", "@tanstack/table-core"],
};

module.exports = nextConfig;
