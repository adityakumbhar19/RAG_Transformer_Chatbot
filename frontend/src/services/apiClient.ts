import { ENDPOINTS } from "./endpoints";
const BASE = import.meta.env.VITE_API_BASE_URL ?? "";
let token = ""; // memory only
export const setToken = (t: string) => { token = t; };
export const getToken = () => token;
export function url(key: keyof typeof ENDPOINTS, id = "") {
  if (!ENDPOINTS[key]) throw new Error(`The "${key}" endpoint isn't configured yet.`);
  return BASE + ENDPOINTS[key].replace(":id", encodeURIComponent(id));
}
let refreshing: Promise<any> | null = null;
export function refresh() {
  refreshing ??= (async () => {
    const r = await fetch(url("refresh"), { method: "POST", credentials: "include" });
    if (!r.ok) throw new Error("Your session has expired. Sign in again.");
    const data = await r.json();
    setToken(data.access_token);
    return data;
  })().finally(() => { refreshing = null; });
  return refreshing;
}
export async function request(target: string, init: RequestInit = {}, retry = true): Promise<Response> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (typeof init.body === "string") headers.set("Content-Type", "application/json");
  const r = await fetch(target, { ...init, headers, credentials: "include" });
  if (r.status === 401 && token && retry) {
    try { await refresh(); } catch (e) { window.dispatchEvent(new Event("signed-out")); throw e; }
    return request(target, init, false);
  }
  if (!r.ok) {
    const body = await r.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "The request failed. Try again.");
  }
  return r;
}
export const json = <T,>(target: string, method = "GET", body?: unknown): Promise<T> =>
  request(target, { method, body: body ? JSON.stringify(body) : undefined })
    .then((r) => (r.status === 204 ? undefined : r.json()) as T);
