import type { Source } from '../types'

interface Props {
  sources: Source[]
  activeCitation: number | null
  onSelect: (n: number | null) => void
  isRetrieving: boolean
}

/**
 * The passages an answer was built from, with their relevance.
 *
 * Rendered as soon as retrieval finishes, which is before the first token
 * arrives, so the evidence is readable while the answer is still being written.
 */
export function EvidenceRail({ sources, activeCitation, onSelect, isRetrieving }: Props) {
  return (
    <aside className="rail" aria-label="Retrieved passages">
      <header className="panel-head">
        <h2 className="panel-title">Evidence</h2>
        {sources.length > 0 && <span className="rail-count">{sources.length}</span>}
      </header>

      {isRetrieving && sources.length === 0 && (
        <p className="panel-empty">Searching your documents…</p>
      )}

      {!isRetrieving && sources.length === 0 && (
        <p className="panel-empty">
          Passages used to answer appear here, with the citation numbers that mark them in
          the text.
        </p>
      )}

      <ul className="plain-list">
        {sources.map((source) => {
          const isActive = activeCitation === source.n
          return (
            <li key={`${source.source}-${source.chunk_index}`}>
              <button
                type="button"
                className={`evidence${isActive ? ' evidence-active' : ''}`}
                onClick={() => onSelect(isActive ? null : source.n)}
                aria-expanded={isActive}
              >
                <span className="evidence-head">
                  <span className="evidence-n">{source.n}</span>
                  <span className="evidence-source" title={source.source}>
                    {source.source}
                  </span>
                </span>

                <span className="meter" aria-hidden="true">
                  <span
                    className="meter-fill"
                    style={{ transform: `scaleX(${Math.max(source.score, 0.02)})` }}
                  />
                </span>
                <span className="evidence-score">
                  {Math.round(source.score * 100)}% match, passage {source.chunk_index + 1}
                </span>

                <span className={`evidence-excerpt${isActive ? ' evidence-open' : ''}`}>
                  {source.excerpt}
                </span>
              </button>
            </li>
          )
        })}
      </ul>
    </aside>
  )
}
