import { useEffect, useRef, useState } from 'react'

interface Props {
  onSend: (text: string) => void
  onStop: () => void
  isStreaming: boolean
  disabled?: boolean
}

export function Composer({ onSend, onStop, isStreaming, disabled }: Props) {
  const [value, setValue] = useState('')
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Grow with the content up to a cap, rather than scrolling a one-line box.
  useEffect(() => {
    const node = textareaRef.current
    if (!node) return
    node.style.height = 'auto'
    node.style.height = `${Math.min(node.scrollHeight, 200)}px`
  }, [value])

  const submit = () => {
    if (!value.trim() || isStreaming) return
    onSend(value)
    setValue('')
  }

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault()
        submit()
      }}
    >
      <textarea
        ref={textareaRef}
        className="composer-input"
        value={value}
        rows={1}
        placeholder="Ask about your documents"
        disabled={disabled}
        onChange={(event) => setValue(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault()
            submit()
          }
        }}
      />
      {isStreaming ? (
        <button type="button" className="send-button" onClick={onStop}>
          Stop
        </button>
      ) : (
        <button type="submit" className="send-button" disabled={!value.trim() || disabled}>
          Ask
        </button>
      )}
    </form>
  )
}
