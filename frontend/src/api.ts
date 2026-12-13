import type {
  Conversation,
  Document,
  Health,
  IngestResult,
  Message,
  StreamEvent,
} from './types'

const BASE = '/api'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message)
  }
}

async function detailOf(response: Response, fallback: string): Promise<string> {
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') return body.detail
  } catch {
    // No JSON body; the status-based message stands.
  }
  return fallback
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
    ...init,
  })

  if (!response.ok) {
    throw new ApiError(
      await detailOf(response, `Request failed (${response.status})`),
      response.status,
    )
  }
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

export const api = {
  health: () => request<Health>('/health'),

  listConversations: () => request<Conversation[]>('/conversations'),
  getMessages: (id: string) => request<Message[]>(`/conversations/${id}/messages`),
  renameConversation: (id: string, title: string) =>
    request<Conversation>(`/conversations/${id}`, {
      method: 'PATCH',
      body: JSON.stringify({ title }),
    }),
  deleteConversation: (id: string) =>
    request<void>(`/conversations/${id}`, { method: 'DELETE' }),

  listDocuments: () => request<Document[]>('/documents'),
  deleteDocument: (source: string) =>
    request<void>(`/documents/${encodeURIComponent(source)}`, { method: 'DELETE' }),
  uploadDocument: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<IngestResult>('/documents/upload', { method: 'POST', body: form })
  },
}

/**
 * Opens the chat stream and yields parsed SSE events.
 *
 * Uses fetch rather than EventSource, because EventSource cannot send a POST
 * body and the question has to go up somehow.
 */
export async function* streamChat(
  message: string,
  conversationId: string | null,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const response = await fetch(`${BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, conversation_id: conversationId }),
    signal,
  })

  if (!response.ok || !response.body) {
    yield {
      type: 'error',
      message: await detailOf(response, `Chat failed (${response.status})`),
    }
    return
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    // SSE frames are separated by a blank line.
    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const parsed = parseFrame(buffer.slice(0, boundary))
      buffer = buffer.slice(boundary + 2)
      if (parsed) yield parsed
      boundary = buffer.indexOf('\n\n')
    }
  }
}

function parseFrame(frame: string): StreamEvent | null {
  let name = ''
  let data = ''
  for (const line of frame.split('\n')) {
    if (line.startsWith('event: ')) name = line.slice(7).trim()
    else if (line.startsWith('data: ')) data += line.slice(6)
  }
  if (!name || !data) return null
  try {
    return { type: name, ...JSON.parse(data) } as StreamEvent
  } catch {
    return null
  }
}
