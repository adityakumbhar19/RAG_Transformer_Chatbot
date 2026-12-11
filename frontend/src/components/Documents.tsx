import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Trash2, X } from "lucide-react";
import { toast } from "sonner";
import { documents } from "../services/api";
type Set = (v: string[]) => void;
type Props = { open: boolean; close: () => void; selected: string[]; setSelected: Set; methods: string[]; setMethods: Set };
const flip = (list: string[], v: string) => list.includes(v) ? list.filter((x) => x !== v) : [...list, v];
export default function Documents({ open, close, selected, setSelected, methods, setMethods }: Props) {
  const qc = useQueryClient();
  const { data = [], error, isLoading } = useQuery({ queryKey: ["documents"], queryFn: documents.list, retry: false,
    refetchInterval: (q) => q.state.data?.some((d) => !["completed", "failed"].includes(d.status)) ? 2000 : false });
  const remove = (id: string) => documents.remove(id)
    .then(() => { setSelected(selected.filter((x) => x !== id)); qc.invalidateQueries({ queryKey: ["documents"] }); })
    .catch((e) => toast.error(e.message));
  if (!open) return null;
  return (
    <aside className="fixed inset-y-0 right-0 z-20 w-80 max-w-full overflow-y-auto border-l border-slate-200 bg-white p-4 lg:static">
      <div className="flex justify-between"><h2 className="font-semibold">Documents</h2><button aria-label="Close" onClick={close}><X size={18} /></button></div>
      {isLoading && <p>Loading…</p>}
      {error && <p className="text-sm">{error.message}</p>}
      {!isLoading && !error && !data.length && <p className="text-sm text-slate-500">No documents yet. Use + to upload a PDF.</p>}
      {data.map((d) => (
        <div key={d.id} className="flex items-start gap-2 border-b border-slate-100 py-3 text-sm">
          <input type="checkbox" aria-label={`Use ${d.filename}`} disabled={d.status !== "completed"} checked={selected.includes(d.id)} onChange={() => setSelected(flip(selected, d.id))} />
          <div className="min-w-0 flex-1"><p className="truncate">{d.filename}</p>
            <p className="text-xs text-slate-500">PDF, {d.status}{d.page_count ? `, ${d.page_count} pages` : ""}{d.created_at ? `, ${new Date(d.created_at).toLocaleDateString()}` : ""}</p></div>
          <button aria-label={`Delete ${d.filename}`} onClick={() => remove(d.id)}><Trash2 size={15} /></button>
        </div>))}
      <h3 className="mt-6 mb-2 font-semibold">Search methods</h3>
      {["BM25", "RRF", "CrossEncoder"].map((m) => <label key={m} className="block text-sm"><input type="checkbox" checked={methods.includes(m)} onChange={() => setMethods(flip(methods, m))} /> {m}</label>)}
    </aside>);
}
