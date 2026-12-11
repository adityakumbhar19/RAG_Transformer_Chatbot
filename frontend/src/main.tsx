import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";
import AuthPage from "./pages/AuthPage";
import ChatPage from "./pages/ChatPage";
import { refresh, setToken, json, url } from "./services/apiClient";
import type { User } from "./services/types";
import "./index.css";
const client = new QueryClient();
function App() {
  const [user, setUser] = useState<User | null>();
  const clear = () => { setToken(""); client.clear(); setUser(null); };
  useEffect(() => {
    refresh().then((d) => setUser(d.user)).catch(() => setUser(null));
    window.addEventListener("signed-out", clear);
    return () => window.removeEventListener("signed-out", clear);
  }, []);
  if (user === undefined) return <p className="p-8">Loading…</p>;
  const logout = () => { json(url("logout"), "POST").catch(() => {}).finally(clear); };
  const chat = user ? <ChatPage user={user} onLogout={logout} /> : <Navigate to="/login" replace />;
  const auth = (register: boolean) => user ? <Navigate to="/" replace /> : <AuthPage key={String(register)} register={register} onLogin={setUser} />;
  return (
    <Routes>
      <Route path="/login" element={auth(false)} />
      <Route path="/register" element={auth(true)} />
      <Route path="/" element={chat} />
      <Route path="/c/:id" element={chat} />
      <Route path="*" element={<Navigate to="/" />} />
    </Routes>
  );
}
createRoot(document.getElementById("root")!).render(
  <QueryClientProvider client={client}><BrowserRouter><App /><Toaster richColors /></BrowserRouter></QueryClientProvider>);
