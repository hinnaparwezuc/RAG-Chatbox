export interface Source {
  n: number
  source: string
  chunk_index: number
  score: number
  excerpt: string
}

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  created_at: string
  sources: Source[]
}

export interface Conversation {
  id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
}

export interface Document {
  source: string
  chunks: number
  file_type: string
  ingested_at: string
}

export interface Health {
  status: string
  embedding_backend: string
  embedding_model: string
  llm_backend: string
  generation_model: string
  indexed_chunks: number
  documents: number
  api_key_configured: boolean
}

export interface IngestResult {
  source: string
  chunks_added: number
  chunks_skipped: number
  characters: number
}

export type StreamEvent =
  | { type: 'start'; conversation_id: string }
  | { type: 'sources'; sources: Source[]; search_query: string }
  | { type: 'token'; text: string }
  | { type: 'done'; title: string | null; retrieved: number }
  | { type: 'error'; message: string }
