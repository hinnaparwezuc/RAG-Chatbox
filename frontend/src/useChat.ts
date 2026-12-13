import { useCallback, useEffect, useRef, useState } from 'react'
import { api, streamChat } from './api'
import type { Conversation, Message, Source } from './types'

/**
 * Owns conversation state: which thread is open, its messages, and the
 * in-flight turn.
 *
 * The streaming answer is held apart from `messages` so each token appends to
 * one string instead of rewriting history on every frame. When the stream ends,
 * history is re-read from the server, so what is rendered matches what was
 * persisted rather than what the client happened to assemble.
 */
export function useChat() {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null)
  const [streamingText, setStreamingText] = useState('')
  const [streamingSources, setStreamingSources] = useState<Source[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const refreshConversations = useCallback(async () => {
    try {
      setConversations(await api.listConversations())
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load threads')
    }
  }, [])

  useEffect(() => {
    void refreshConversations()
  }, [refreshConversations])

  const openConversation = useCallback(async (id: string | null) => {
    abortRef.current?.abort()
    setActiveId(id)
    setStreamingText('')
    setStreamingSources([])
    setPendingQuestion(null)
    setIsStreaming(false)
    setError(null)
    if (!id) {
      setMessages([])
      return
    }
    try {
      setMessages(await api.getMessages(id))
    } catch (err) {
      setMessages([])
      setError(err instanceof Error ? err.message : 'Could not open this thread')
    }
  }, [])

  const send = useCallback(
    async (text: string) => {
      const question = text.trim()
      if (!question || isStreaming) return

      const controller = new AbortController()
      abortRef.current = controller

      setError(null)
      setPendingQuestion(question)
      setStreamingText('')
      setStreamingSources([])
      setIsStreaming(true)

      let conversationId = activeId
      let answer = ''
      let failed: string | null = null

      try {
        for await (const event of streamChat(question, conversationId, controller.signal)) {
          if (event.type === 'start') {
            conversationId = event.conversation_id
            setActiveId(event.conversation_id)
          } else if (event.type === 'sources') {
            setStreamingSources(event.sources)
          } else if (event.type === 'token') {
            answer += event.text
            setStreamingText(answer)
          } else if (event.type === 'error') {
            failed = event.message
          }
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          failed = err instanceof Error ? err.message : 'The stream stopped unexpectedly'
        }
      }

      if (controller.signal.aborted) return

      if (!failed && conversationId) {
        try {
          setMessages(await api.getMessages(conversationId))
        } catch {
          failed = 'The answer was generated but could not be reloaded.'
        }
      }

      if (failed) setError(failed)
      setPendingQuestion(null)
      setStreamingText('')
      setStreamingSources([])
      setIsStreaming(false)
      void refreshConversations()
    },
    [activeId, isStreaming, refreshConversations],
  )

  const stop = useCallback(() => {
    abortRef.current?.abort()
    setIsStreaming(false)
    setPendingQuestion(null)
    setStreamingText('')
  }, [])

  const remove = useCallback(
    async (id: string) => {
      await api.deleteConversation(id)
      if (id === activeId) void openConversation(null)
      void refreshConversations()
    },
    [activeId, openConversation, refreshConversations],
  )

  const rename = useCallback(
    async (id: string, title: string) => {
      await api.renameConversation(id, title)
      void refreshConversations()
    },
    [refreshConversations],
  )

  // Whatever evidence is newest on screen: the live turn's, or the last answer's.
  const lastAnswer = [...messages].reverse().find((m) => m.role === 'assistant')
  const latestSources =
    streamingSources.length > 0 ? streamingSources : (lastAnswer?.sources ?? [])

  return {
    conversations,
    activeId,
    messages,
    pendingQuestion,
    streamingText,
    latestSources,
    isStreaming,
    error,
    clearError: () => setError(null),
    send,
    stop,
    openConversation,
    newConversation: () => openConversation(null),
    remove,
    rename,
  }
}
