import { useEffect, useRef } from 'react'
import { renderAnswer } from '../format'
import type { Message } from '../types'

interface Props {
  messages: Message[]
  pendingQuestion: string | null
  streamingText: string
  isStreaming: boolean
  activeCitation: number | null
  onCite: (n: number) => void
}

export function Transcript({
  messages,
  pendingQuestion,
  streamingText,
  isStreaming,
  activeCitation,
  onCite,
}: Props) {
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' })
  }, [messages.length, streamingText, pendingQuestion])

  const isEmpty = messages.length === 0 && !pendingQuestion && !streamingText

  return (
    <div className="transcript">
      {isEmpty && (
        <div className="opening">
          <p className="opening-line">
            Answers here are built from the documents you have indexed, and every claim
            carries the passage it came from.
          </p>
          <p className="opening-sub">
            The thread is remembered, so you can follow up without repeating yourself.
          </p>
        </div>
      )}

      {/* A thread you are reading sits on the composer, not at the top. */}
      <div className="turns">
        {messages.map((message) =>
        message.role === 'user' ? (
          <article className="turn turn-you" key={message.id}>
            <p className="you-text">{message.content}</p>
          </article>
        ) : (
          <article className="turn turn-agent" key={message.id}>
            <div className="answer">
              {renderAnswer(message.content, { onCite, activeCitation })}
            </div>
            </article>
          ),
        )}

        {pendingQuestion && (
        <article className="turn turn-you">
          <p className="you-text">{pendingQuestion}</p>
        </article>
      )}

        {pendingQuestion && (streamingText || isStreaming) && (
          <article className="turn turn-agent">
            <div className="answer">
              {streamingText ? (
                <>
                  {renderAnswer(streamingText, { onCite, activeCitation })}
                  <span className="caret" aria-hidden="true" />
                </>
              ) : (
                <p className="answer-paragraph thinking">
                  Reading the passages
                  <span className="caret" aria-hidden="true" />
                </p>
              )}
            </div>
          </article>
        )}
      </div>

      <div ref={endRef} />
    </div>
  )
}
