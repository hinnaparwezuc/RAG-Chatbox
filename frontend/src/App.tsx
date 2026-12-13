import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import { Composer } from './components/Composer'
import { DocumentPanel } from './components/DocumentPanel'
import { EvidenceRail } from './components/EvidenceRail'
import { ThreadList } from './components/ThreadList'
import { Transcript } from './components/Transcript'
import type { Health } from './types'
import { useChat } from './useChat'

export default function App() {
  const chat = useChat()
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState(false)
  const [activeCitation, setActiveCitation] = useState<number | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)

  const loadHealth = useCallback(async () => {
    try {
      setHealth(await api.health())
      setHealthError(false)
    } catch {
      setHealthError(true)
    }
  }, [])

  useEffect(() => {
    void loadHealth()
  }, [loadHealth])

  useEffect(() => {
    setActiveCitation(null)
  }, [chat.activeId])

  const noDocuments = health !== null && health.indexed_chunks === 0
  const activeTitle = chat.conversations.find((c) => c.id === chat.activeId)?.title

  return (
    <div className="shell">
      <aside className={`sidebar${sidebarOpen ? ' sidebar-open' : ''}`}>
        <div className="brand">
          <h1 className="brand-name">RAG-Chatbox</h1>
          <p className="brand-sub">
            {health
              ? `${health.documents} document${health.documents === 1 ? '' : 's'}, ${health.indexed_chunks} passages`
              : 'Connecting to the server'}
          </p>
        </div>

        <ThreadList
          conversations={chat.conversations}
          activeId={chat.activeId}
          onOpen={(id) => {
            void chat.openConversation(id)
            setSidebarOpen(false)
          }}
          onNew={() => {
            chat.newConversation()
            setSidebarOpen(false)
          }}
          onDelete={(id) => void chat.remove(id)}
          onRename={(id, title) => void chat.rename(id, title)}
        />

        <DocumentPanel onChange={() => void loadHealth()} />

        {health && (
          <p className="footprint">
            {health.generation_model} over {health.embedding_model}
          </p>
        )}
      </aside>

      <main className="main">
        <header className="topbar">
          <button
            type="button"
            className="ghost-button sidebar-toggle"
            onClick={() => setSidebarOpen((open) => !open)}
            aria-expanded={sidebarOpen}
          >
            Threads
          </button>
          <span className="topbar-title">{activeTitle ?? 'New thread'}</span>
        </header>

        {healthError && (
          <p className="notice notice-bad">
            The backend is not responding. Start it with{' '}
            <code className="inline-code">uvicorn app.main:app --reload</code> in the
            backend folder.
          </p>
        )}

        {noDocuments && !healthError && (
          <p className="notice">
            Nothing is indexed yet, so answers will not be grounded. Add a file under
            Documents, or run the ingest script on a folder.
          </p>
        )}

        {chat.error && (
          <p className="notice notice-bad">
            {chat.error}
            <button type="button" className="ghost-button" onClick={chat.clearError}>
              Dismiss
            </button>
          </p>
        )}

        <Transcript
          messages={chat.messages}
          pendingQuestion={chat.pendingQuestion}
          streamingText={chat.streamingText}
          isStreaming={chat.isStreaming}
          activeCitation={activeCitation}
          onCite={(n) => setActiveCitation((current) => (current === n ? null : n))}
        />

        <Composer
          onSend={(text) => void chat.send(text)}
          onStop={chat.stop}
          isStreaming={chat.isStreaming}
          disabled={healthError}
        />
      </main>

      <EvidenceRail
        sources={chat.latestSources}
        activeCitation={activeCitation}
        onSelect={setActiveCitation}
        isRetrieving={chat.isStreaming && chat.latestSources.length === 0}
      />
    </div>
  )
}
