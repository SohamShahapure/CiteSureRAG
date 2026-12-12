import type { NextConfig } from "next";

// Static export: `next build` writes plain HTML, CSS and JS to `out/`, which any static host can serve.
// The page talks to the FastAPI backend from the browser (NEXT_PUBLIC_API_URL), so it needs no Next server.
// trailingSlash makes /ask/ a folder with its own index.html, which every static host serves.
// NEXT_PUBLIC_BASE_PATH is for a host that serves the site under a sub-path (GitHub Pages: /<repo>).
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || undefined,
};

export default nextConfig;
