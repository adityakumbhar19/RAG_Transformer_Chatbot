import { json, url, request, getToken } from "./apiClient";
import type { Conversation, Doc, Message, Source } from "./types";
export const documents = {
  list: () => json<Doc[]>(url("documents")),
  remove: (id: string) => json(url("document", id), "DELETE"),
  upload: (files: File[], onProgress: (n: number) => void) =>
    new Promise<void>((resolve, reject) => {
      const x = new XMLHttpRequest(), form = new FormData();
      files.forEach((f) => form.append("files", f));
      x.open("POST", url("documents"));
      x.withCredentials = true;
      x.setRequestHeader("Authorization", `Bearer ${getToken()}`);
      x.upload.onprogress = (e) => onProgress(Math.round((e.loaded / e.total) * 100));
      x.onload = () => (x.status < 300 ? resolve() : reject(new Error("Upload failed. Try again.")));
      x.onerror = () => reject(new Error("Network error during upload."));
      x.send(form);
    }),
};
export const conversations = {
  list: () => json<Conversation[]>(url("conversations")),
  create: (title: string) => json<Conversation>(url("conversations"), "POST", { title }),
  pin: (id: string, pinned: boolean) => json(url("conversation", id), "PATCH", { pinned }),
  remove: (id: string) => json(url("conversation", id), "DELETE"),
  messages: (id: string) => json<Message[]>(url("messages", id)),
};
// SSE events: token {text}, sources [Source], error {message}, done {}
export async function streamAnswer(id: string, body: object, signal: AbortSignal,
  onToken: (t: string) => void, onSources: (s: Source[]) => void) {
  const r = await request(url("messages", id), { method: "POST", body: JSON.stringify(body), signal });
  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) throw new Error("The answer was interrupted.");
    buffer = (buffer + value).replace(/\r\n/g, "\n");
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop()!;
    for (const block of blocks) {
      const event = block.match(/^event: *(.*)$/m)?.[1];
      const raw = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5)).join("\n");
      if (event === "done") return;
      if (!raw) continue;
      const data = JSON.parse(raw);
      if (event === "token") onToken(data.text);
      if (event === "sources") onSources(data);
      if (event === "error") throw new Error(data.message);
    }
  }
}
