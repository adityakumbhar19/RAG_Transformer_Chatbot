import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import { Plus, Send, Square, Copy } from "lucide-react";
import { toast } from "sonner";
import { conversations, streamAnswer } from "../services/api";
import type { Message, Source } from "../services/types";
import Upload from "./Upload";
type Pending = { id: string; q: string; a: string; sources: Source[]; error?: string };
const examples = ["Summarize the key points", "What maintenance steps are described?", "List the important dates and figures"];
function Bubble({ m }: { m: Omit<Message, "id"> }) {
  if (m.role === "user") return <div className="ml-auto w-fit max-w-[85%] whitespace-pre-wrap break-words rounded-xl bg-slate-100 px-4 py-2">{m.content}</div>;
  return (
    <div className="md break-words">
      <Markdown remarkPlugins={[gfm]}>{m.content}</Markdown>
      {m.sources?.map((s, i) => <span key={i} className="mr-2 rounded border border-slate-300 px-2 text-xs">{s.filename}{s.page != null && `, p. ${s.page}`}</span>)}
      <button className="btn" aria-label="Copy response" onClick={() => navigator.clipboard.writeText(m.content).then(() => toast.success("Copied"))}><Copy size={14} /></button>
    </div>);
}
export default function Chat({ id, selected, methods }: { id?: string; selected: string[]; methods: string[] }) {
  const [text, setText] = useState(""), [busy, setBusy] = useState(false), [upload, setUpload] = useState(false);
  const [pending, setPending] = useState<Pending | null>(null);
  const abort = useRef<AbortController>(), end = useRef<HTMLDivElement>(null);
  const navigate = useNavigate(), qc = useQueryClient();
  const history = useQuery({ queryKey: ["messages", id], queryFn: () => conversations.messages(id!), enabled: !!id, retry: false });
  const live = pending && pending.id === (id ?? "") ? pending : null;
  useEffect(() => end.current?.scrollIntoView(), [history.data, pending?.a]);
  useEffect(() => () => abort.current?.abort(), []);
  async function send(q: string) {
    if (!q.trim() || busy) return;
    setBusy(true); setText("");
    abort.current = new AbortController();
    let cid = id ?? "";
    setPending({ id: cid, q, a: "", sources: [] });
    try {
      if (!cid) {
        cid = (await conversations.create(q.slice(0, 60))).id;
        setPending({ id: cid, q, a: "", sources: [] });
        navigate(`/c/${cid}`);
        qc.invalidateQueries({ queryKey: ["conversations"] });
      }
      await streamAnswer(cid, { content: q, document_ids: selected, methods }, abort.current.signal,
        (t) => setPending((p) => p && { ...p, a: p.a + t }),
        (sources) => setPending((p) => p && { ...p, sources }));
      await qc.invalidateQueries({ queryKey: ["messages", cid] });
      setPending(null);
    } catch (e) {
      const stopped = (e as Error).name === "AbortError";
      setPending((p) => p && { ...p, error: stopped ? "Generation stopped." : (e as Error).message });
      if (!cid) setText(q);
    } finally { setBusy(false); }
  }
  return (
    <>
      <div className="flex-1 overflow-y-auto p-4">
        <div className="mx-auto max-w-3xl space-y-5">
          {!id && !live && (
            <div className="pt-[12vh]">
              <h1 className="mb-2 text-3xl font-semibold">Ask your documents</h1>
              <p className="mb-5 text-slate-600">Upload PDFs, then ask a question about them.</p>
              {examples.map((x) => <button key={x} className="btn mr-2 mb-2 border border-slate-300" onClick={() => setText(x)}>{x}</button>)}
            </div>)}
          {history.isLoading && <p>Loading messages…</p>}
          {history.error && <p role="alert">{history.error.message} <button className="underline" onClick={() => history.refetch()}>Retry</button></p>}
          {history.data?.map((m) => <Bubble key={m.id} m={m} />)}
          {live && <>
            <Bubble m={{ role: "user", content: live.q }} />
            {live.a ? <Bubble m={{ role: "assistant", content: live.a, sources: live.sources }} /> : !live.error && <p className="animate-pulse text-slate-500">{busy ? "Thinking…" : "No answer was returned."}</p>}
            {live.error && <p role="alert" className="text-red-700">{live.error} <button className="underline" onClick={() => send(live.q)}>Retry</button></p>}
          </>}
          <div ref={end} />
        </div>
      </div>
      <div className="mx-auto w-full max-w-3xl p-3">
        {!!selected.length && <p className="mb-1 text-xs">Searching {selected.length} selected document(s)</p>}
        <div className="flex items-end gap-1 rounded-2xl border border-slate-300 p-2">
          <button className="btn" aria-label="Upload PDFs" onClick={() => setUpload(true)}><Plus size={18} /></button>
          <textarea className="max-h-40 flex-1 resize-none py-2 outline-none [field-sizing:content]" rows={1} aria-label="Question" placeholder="Ask a question about your PDFs" value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(text); } }} />
          {busy ? <button className="btn primary" aria-label="Stop" onClick={() => abort.current?.abort()}><Square size={18} /></button>
            : <button className="btn primary" aria-label="Send" disabled={!text.trim()} onClick={() => send(text)}><Send size={18} /></button>}
        </div>
      </div>
      {upload && <Upload close={() => setUpload(false)} />}
    </>);
}
