import type { ReactNode } from 'react'

/**
 * A deliberately small markdown subset, rendered to React nodes rather than
 * HTML. Nothing reaches dangerouslySetInnerHTML, so model output cannot inject
 * markup no matter what the documents contain.
 *
 * Handles paragraphs, bullet and numbered lists, fenced code, headings, inline
 * bold/italic/code, and `[n]` citation markers — which become buttons wired to
 * the evidence rail.
 */

interface Options {
  onCite?: (n: number) => void
  activeCitation?: number | null
}

const INLINE = /(\*\*[^*]+\*\*|`[^`]+`|_[^_]+_|\[\d+(?:,\s*\d+)*\])/g

function renderInline(text: string, options: Options, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = []

  text.split(INLINE).forEach((part, index) => {
    if (!part) return
    const key = `${keyPrefix}-${index}`

    if (part.startsWith('**') && part.endsWith('**')) {
      nodes.push(<strong key={key}>{part.slice(2, -2)}</strong>)
    } else if (part.startsWith('`') && part.endsWith('`')) {
      nodes.push(
        <code className="inline-code" key={key}>
          {part.slice(1, -1)}
        </code>,
      )
    } else if (part.startsWith('_') && part.endsWith('_')) {
      nodes.push(<em key={key}>{part.slice(1, -1)}</em>)
    } else if (/^\[\d+(?:,\s*\d+)*\]$/.test(part)) {
      part
        .slice(1, -1)
        .split(',')
        .map((n) => Number(n.trim()))
        .forEach((n) => {
          nodes.push(
            <button
              key={`${key}-cite-${n}`}
              type="button"
              className={`cite${options.activeCitation === n ? ' cite-active' : ''}`}
              onClick={() => options.onCite?.(n)}
              aria-label={`Show source ${n}`}
            >
              {n}
            </button>,
          )
        })
    } else {
      nodes.push(part)
    }
  })

  return nodes
}

const isBullet = (value: string) => /^\s*[-*]\s+/.test(value)
const isNumbered = (value: string) => /^\s*\d+[.)]\s+/.test(value)

export function renderAnswer(text: string, options: Options = {}): ReactNode[] {
  const blocks: ReactNode[] = []
  const lines = text.split('\n')
  let index = 0
  let blockKey = 0

  while (index < lines.length) {
    const line = lines[index]

    if (!line.trim()) {
      index += 1
      continue
    }

    if (line.trimStart().startsWith('```')) {
      const body: string[] = []
      index += 1
      while (index < lines.length && !lines[index].trimStart().startsWith('```')) {
        body.push(lines[index])
        index += 1
      }
      index += 1
      blocks.push(
        <pre className="code-block" key={`b${blockKey++}`}>
          <code>{body.join('\n')}</code>
        </pre>,
      )
      continue
    }

    const heading = /^(#{1,4})\s+(.*)$/.exec(line)
    if (heading) {
      const key = `b${blockKey++}`
      blocks.push(
        <h3 className="answer-heading" key={key}>
          {renderInline(heading[2], options, key)}
        </h3>,
      )
      index += 1
      continue
    }

    if (isBullet(line) || isNumbered(line)) {
      const ordered = isNumbered(line)
      const items: string[] = []
      while (
        index < lines.length &&
        (ordered ? isNumbered(lines[index]) : isBullet(lines[index]))
      ) {
        items.push(lines[index].replace(/^\s*(?:[-*]|\d+[.)])\s+/, ''))
        index += 1
      }
      const key = `b${blockKey++}`
      const children = items.map((item, i) => (
        <li key={`${key}-${i}`}>{renderInline(item, options, `${key}-${i}`)}</li>
      ))
      blocks.push(
        ordered ? (
          <ol className="answer-list" key={key}>
            {children}
          </ol>
        ) : (
          <ul className="answer-list" key={key}>
            {children}
          </ul>
        ),
      )
      continue
    }

    const paragraph: string[] = []
    while (
      index < lines.length &&
      lines[index].trim() &&
      !isBullet(lines[index]) &&
      !isNumbered(lines[index]) &&
      !lines[index].trimStart().startsWith('```') &&
      !/^#{1,4}\s/.test(lines[index])
    ) {
      paragraph.push(lines[index])
      index += 1
    }
    const key = `b${blockKey++}`
    blocks.push(
      <p className="answer-paragraph" key={key}>
        {renderInline(paragraph.join(' '), options, key)}
      </p>,
    )
  }

  return blocks
}
