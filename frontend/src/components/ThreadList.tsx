import { useState } from 'react'
import type { Conversation } from '../types'

interface Props {
  conversations: Conversation[]
  activeId: string | null
  onOpen: (id: string) => void
  onNew: () => void
  onDelete: (id: string) => void
  onRename: (id: string, title: string) => void
}

export function ThreadList({
  conversations,
  activeId,
  onOpen,
  onNew,
  onDelete,
  onRename,
}: Props) {
  const [editingId, setEditingId] = useState<string | null>(null)
  const [draft, setDraft] = useState('')

  const commit = (id: string) => {
    const title = draft.trim()
    if (title) onRename(id, title)
    setEditingId(null)
  }

  return (
    <section className="panel">
      <header className="panel-head">
        <h2 className="panel-title">Threads</h2>
        <button type="button" className="ghost-button" onClick={onNew}>
          New
        </button>
      </header>

      {conversations.length === 0 ? (
        <p className="panel-empty">Ask something to start the first thread.</p>
      ) : (
        <ul className="plain-list">
          {conversations.map((conversation) => (
            <li key={conversation.id}>
              <div
                className={`thread${conversation.id === activeId ? ' thread-active' : ''}`}
              >
                {editingId === conversation.id ? (
                  <input
                    className="thread-input"
                    value={draft}
                    autoFocus
                    onChange={(event) => setDraft(event.target.value)}
                    onBlur={() => commit(conversation.id)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter') commit(conversation.id)
                      if (event.key === 'Escape') setEditingId(null)
                    }}
                    aria-label="Thread name"
                  />
                ) : (
                  <button
                    type="button"
                    className="thread-open"
                    onClick={() => onOpen(conversation.id)}
                    onDoubleClick={() => {
                      setEditingId(conversation.id)
                      setDraft(conversation.title)
                    }}
                    title="Double-click to rename"
                  >
                    <span className="thread-name">{conversation.title}</span>
                    <span className="thread-meta">
                      {conversation.message_count} message
                      {conversation.message_count === 1 ? '' : 's'}
                    </span>
                  </button>
                )}
                <button
                  type="button"
                  className="remove"
                  onClick={() => onDelete(conversation.id)}
                  aria-label={`Delete ${conversation.title}`}
                >
                  &times;
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
