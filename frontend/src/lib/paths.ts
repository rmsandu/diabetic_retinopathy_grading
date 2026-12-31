/**
 * A path inside the app that also works when the app is served under a sub-path, as the GitHub
 * Pages demo is (/<repo>/, see vite.static.config.ts). Router <Link>s handle that themselves; use
 * this for plain <a href> and <link href>. appPath("/model") is "/model" in a normal build.
 */
export function appPath(path: string): string {
  return import.meta.env.BASE_URL.replace(/\/$/, "") + path;
}
