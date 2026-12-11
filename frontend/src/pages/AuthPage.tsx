import { FormEvent, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { json, url, setToken } from "../services/apiClient";
import type { User } from "../services/types";
export default function AuthPage({ register, onLogin }: { register: boolean; onLogin: (u: User) => void }) {
  const [show, setShow] = useState(false), [busy, setBusy] = useState(false), [error, setError] = useState("");
  const navigate = useNavigate();
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = Object.fromEntries(new FormData(e.currentTarget)) as Record<string, string>;
    if (register && f.password !== f.confirm) return setError("Passwords do not match.");
    setBusy(true); setError("");
    try {
      if (register) {
        await json(url("register"), "POST", { full_name: f.full_name, email: f.email, password: f.password });
        toast.success("Account created. Sign in to continue.");
        navigate("/login");
      } else {
        const d = await json<{ access_token: string; user: User }>(url("login"), "POST",
          { email: f.email, password: f.password, remember: !!f.remember });
        setToken(d.access_token); onLogin(d.user);
      }
    } catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }
  const input = (name: string, label: string, type: string, min?: number) => (
    <label className="block text-sm">{label}<input className="field mt-1" name={name} type={type} minLength={min} required /></label>);
  const pw = show ? "text" : "password";
  return (
    <main className="grid min-h-dvh place-items-center bg-slate-50 p-4">
      <form onSubmit={submit} className="w-full max-w-sm space-y-4 rounded-xl border border-slate-200 bg-white p-6">
        <h1 className="text-2xl font-semibold">{register ? "Create your account" : "Sign in to DocInsight RAG"}</h1>
        {register && input("full_name", "Full name", "text")}
        {input("email", "Email", "email")}
        {input("password", "Password", pw, register ? 8 : undefined)}
        {register && input("confirm", "Confirm password", pw)}
        <div className="flex justify-between text-sm">
          {register ? <span /> : <label><input type="checkbox" name="remember" /> Remember me</label>}
          <button type="button" onClick={() => setShow(!show)}>{show ? "Hide" : "Show"} password</button>
        </div>
        {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
        <button className="btn primary w-full" disabled={busy}>{busy ? "Please wait…" : register ? "Create account" : "Sign in"}</button>
        <Link className="block text-center text-sm underline" to={register ? "/login" : "/register"}>
          {register ? "I already have an account" : "Create an account"}</Link>
      </form>
    </main>);
}
