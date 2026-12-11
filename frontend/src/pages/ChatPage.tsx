import { useState } from "react";
import { useParams } from "react-router-dom";
import { Menu, FileText } from "lucide-react";
import Sidebar from "../components/Sidebar";
import Chat from "../components/Chat";
import Documents from "../components/Documents";
import type { User } from "../services/types";
export default function ChatPage({ user, onLogout }: { user: User; onLogout: () => void }) {
  const { id } = useParams();
  const [menu, setMenu] = useState(false), [panel, setPanel] = useState(false), [collapsed, setCollapsed] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [methods, setMethods] = useState(["BM25", "RRF", "CrossEncoder"]);
  return (
    <div className="flex h-dvh overflow-hidden">
      {(menu || panel) && <div className="fixed inset-0 z-10 bg-black/30 lg:hidden" onClick={() => { setMenu(false); setPanel(false); }} />}
      <Sidebar user={user} onLogout={onLogout} open={menu} close={() => setMenu(false)} collapsed={collapsed} toggle={() => setCollapsed(!collapsed)} />
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex justify-between border-b border-slate-200 p-2">
          <button className="btn lg:invisible" aria-label="Open menu" onClick={() => setMenu(true)}><Menu size={18} /></button>
          <button className="btn" onClick={() => setPanel(!panel)}><FileText size={18} /> Documents</button>
        </header>
        <Chat id={id} selected={selected} methods={methods} />
      </main>
      <Documents open={panel} close={() => setPanel(false)} selected={selected} setSelected={setSelected} methods={methods} setMethods={setMethods} />
    </div>);
}
