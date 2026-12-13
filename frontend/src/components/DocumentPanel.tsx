import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { Document } from '../types'

const ACCEPT = '.txt,.md,.markdown,.pdf,.html,.htm,.rst'

export function DocumentPanel({ onChange }: { onChange?: () => void }) {
  const [documents, setDocuments] = useState<Document[]>([])
  const [status, setStatus] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    try {
      setDocuments(await api.listDocuments())
    } catch {
      setStatus('Could not reach the server.')
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const upload = async (files: FileList | null) => {
    if (!files?.length) return
    setBusy(true)
    setStatus(null)

    let added = 0
    const failures: string[] = []
    for (const file of Array.from(files)) {
      try {
        added += (await api.uploadDocument(file)).chunks_added
      } catch (err) {
        failures.push(err instanceof Error ? err.message : file.name)
      }
    }

    setBusy(false)
    if (inputRef.current) inputRef.current.value = ''
    setStatus(
      failures.length > 0
        ? failures[0]
        : added === 0
          ? 'Already indexed. Nothing changed.'
          : `Indexed ${added} passage${added === 1 ? '' : 's'}.`,
    )
    await refresh()
    onChange?.()
  }

  const remove = async (source: string) => {
    await api.deleteDocument(source)
    setStatus(`Removed ${source}.`)
    await refresh()
    onChange?.()
  }

  const total = documents.reduce((sum, doc) => sum + doc.chunks, 0)

  return (
    <section className="panel">
      <header className="panel-head">
        <h2 className="panel-title">Documents</h2>
        <button
          type="button"
          className="ghost-button"
          onClick={() => inputRef.current?.click()}
          disabled={busy}
        >
          {busy ? 'Adding' : 'Add'}
        </button>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          multiple
          hidden
          onChange={(event) => void upload(event.target.files)}
        />
      </header>

      {documents.length === 0 ? (
        <p className="panel-empty">
          Nothing indexed yet. Add a text, markdown, PDF or HTML file and the agent can
          answer from it.
        </p>
      ) : (
        <>
          <ul className="plain-list">
            {documents.map((doc) => (
              <li key={doc.source} className="document">
                <span className="document-name" title={doc.source}>
                  {doc.source}
                </span>
                <span className="document-count">{doc.chunks}</span>
                <button
                  type="button"
                  className="remove"
                  onClick={() => void remove(doc.source)}
                  aria-label={`Remove ${doc.source}`}
                >
                  &times;
                </button>
              </li>
            ))}
          </ul>
          <p className="panel-foot">
            {total} passage{total === 1 ? '' : 's'} indexed
          </p>
        </>
      )}

      {status && <p className="panel-status">{status}</p>}
    </section>
  )
}
