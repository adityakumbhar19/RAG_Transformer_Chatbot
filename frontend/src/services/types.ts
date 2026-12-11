// Proposed shapes: adjust to match the real backend.
export type User = { id: string; email: string; full_name?: string };
export type Doc = { id: string; filename: string; status: string; page_count?: number; created_at?: string };
export type Conversation = { id: string; title: string; pinned: boolean };
export type Source = { filename: string; page?: number };
export type Message = { id: string; role: "user" | "assistant"; content: string; sources?: Source[] };
