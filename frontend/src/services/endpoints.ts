// Fill these in when FastAPI exists. Paths are relative to VITE_API_BASE_URL; ":id" is replaced.
export const ENDPOINTS = {
  register: "",       // POST {full_name,email,password}
  login: "",          // POST {email,password,remember} -> {access_token,user}; sets refresh cookie
  refresh: "",        // POST (cookie) -> {access_token,user}
  logout: "",         // POST
  documents: "",      // GET -> Doc[] ; POST multipart "files"
  document: "",       // DELETE, with :id
  conversations: "",  // GET -> Conversation[] ; POST {title} -> Conversation
  conversation: "",   // PATCH {pinned} ; DELETE, with :id
  messages: "",       // GET -> Message[] ; POST {content,document_ids,methods} -> SSE, with :id
};
