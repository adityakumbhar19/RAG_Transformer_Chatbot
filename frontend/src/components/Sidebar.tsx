import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { SquarePen, PanelLeft, Pin, Trash2, LogOut, MessageSquare } from "lucide-react";
import { toast } from "sonner";
import { conversations } from "../services/api";
import type { User } from "../services/types";
type Props = { user: User; onLogout: () => void; open: boolean; close: () => void; collapsed: boolean; toggle: () => void };
export default function Sidebar({ user, onLogout, open, close, collapsed, toggle }: Props) {
  const [search, setSearch] = useState("");
  const { id } = useParams(), navigate = useNavigate(), qc = useQueryClient();
  const { data = [], error } = useQuery({ queryKey: ["conversations"], queryFn: conversations.list, retry: false });
  const hide = collapsed ? "lg:hidden" : "";
  const act = (p: Promise<unknown>, after?: () => void) =>
    p.then(() => { after?.(); qc.invalidateQueries({ queryKey: ["conversations"] }); }).catch((e) => toast.error(e.message));
  const list = data.filter((c) => c.title.toLowerCase().includes(search.toLowerCase()))
    .sort((a, b) => Number(b.pinned) - Number(a.pinned));
  return (
    <aside className={`fixed inset-y-0 left-0 z-20 flex w-72 flex-col gap-2 bg-blue-950 p-3 text-white transition-transform lg:static lg:translate-x-0 ${open ? "" : "-translate-x-full"} ${collapsed ? "lg:w-16" : ""} [&_.btn:hover]:bg-white/10`}>
      <div className="flex items-center justify-between">
        <strong className={hide}>DocInsight RAG</strong>
        <button className="btn hidden lg:inline-flex" aria-label="Toggle sidebar" onClick={toggle}><PanelLeft size={18} /></button>
      </div>
      <Link className="btn border border-white/20" to="/" onClick={close} aria-label="New chat"><SquarePen size={18} /><span className={hide}>New chat</span></Link>
      <input className={`field bg-white/10 text-sm ${hide}`} placeholder="Search conversations" value={search} onChange={(e) => setSearch(e.target.value)} />
      <nav className="flex-1 overflow-y-auto">
        {error && <p className={`text-sm text-blue-200 ${hide}`}>{error.message}</p>}
        {!error && !list.length && <p className={`text-sm text-blue-200 ${hide}`}>No conversations found.</p>}
        {list.map((c) => (
          <div key={c.id} className={`flex items-center rounded-lg ${c.id === id ? "bg-white/15" : ""}`}>
            <Link to={`/c/${c.id}`} onClick={close} title={c.title} className="btn min-w-0 flex-1 !justify-start">
              <MessageSquare size={16} className="shrink-0" /><span className={`truncate ${hide}`}>{c.title}</span></Link>
            <button className={`btn !px-1 ${hide}`} aria-label={c.pinned ? "Unpin" : "Pin"} onClick={() => act(conversations.pin(c.id, !c.pinned))}><Pin size={14} fill={c.pinned ? "currentColor" : "none"} /></button>
            <button className={`btn !px-1 ${hide}`} aria-label="Delete conversation" onClick={() => act(conversations.remove(c.id), () => { if (c.id === id) navigate("/"); })}><Trash2 size={14} /></button>
          </div>))}
      </nav>
      <p className={`truncate text-sm ${hide}`}>{user.full_name || user.email}</p>
      <button className="btn" onClick={onLogout} aria-label="Log out"><LogOut size={18} /><span className={hide}>Log out</span></button>
    </aside>);
}
