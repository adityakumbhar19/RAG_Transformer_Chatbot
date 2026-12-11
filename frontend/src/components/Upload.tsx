import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { documents } from "../services/api";
const MAX_MB = 25; // match the backend limit once it exists
export default function Upload({ close }: { close: () => void }) {
  const [files, setFiles] = useState<File[]>([]), [progress, setProgress] = useState<number | null>(null);
  const qc = useQueryClient();
  const add = (list: FileList | null) => {
    const all = Array.from(list ?? []);
    const ok = all.filter((f) => f.name.toLowerCase().endsWith(".pdf") && f.size <= MAX_MB * 1048576);
    if (ok.length < all.length) toast.error(`Only PDFs up to ${MAX_MB} MB can be added.`);
    setFiles((old) => [...old, ...ok]);
  };
  async function start() {
    setProgress(0);
    try {
      await documents.upload(files, setProgress);
      qc.invalidateQueries({ queryKey: ["documents"] });
      toast.success("Upload complete. Processing status is in Documents.");
      close();
    } catch (e) { toast.error((e as Error).message); setProgress(null); }
  }
  return (
    <div className="fixed inset-0 z-30 grid place-items-center bg-black/30 p-4">
      <div role="dialog" aria-label="Upload PDFs" className="max-h-full w-full max-w-md space-y-3 overflow-y-auto rounded-xl bg-white p-5">
        <label className="block cursor-pointer rounded-lg border-2 border-dashed border-slate-300 p-8 text-center"
          onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); if (progress === null) add(e.dataTransfer.files); }}>
          Drop PDFs here or choose files
          <input type="file" accept="application/pdf" multiple className="sr-only" disabled={progress !== null} onChange={(e) => add(e.target.files)} />
        </label>
        {files.map((f, i) => <div key={i} className="flex justify-between gap-2 text-sm"><span className="truncate">{f.name}</span>
          <button disabled={progress !== null} onClick={() => setFiles(files.filter((_, j) => j !== i))}>Remove</button></div>)}
        {progress !== null && <progress className="w-full" max={100} value={progress} />}
        <div className="flex justify-end gap-2">
          <button className="btn" disabled={progress !== null} onClick={close}>Cancel</button>
          <button className="btn primary" disabled={!files.length || progress !== null} onClick={start}>Upload</button>
        </div>
      </div>
    </div>);
}
