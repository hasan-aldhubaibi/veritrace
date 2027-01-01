import React, { useMemo } from 'react';
import ReactMarkdown from 'react-markdown';
import rehypeKatex from 'rehype-katex';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';

interface MathMarkdownProps {
  content: string;
  highlightQuote?: string | null;
  inline?: boolean;
  className?: string;
}

interface HastNode {
  type: string;
  value?: string;
  tagName?: string;
  properties?: {
    className?: string[] | string;
    [key: string]: unknown;
  };
  children?: HastNode[];
}

interface VirtualSegment {
  kind: 'text' | 'math';
  node: HastNode;
  parent: HastNode;
  start: number;
  end: number;
  rawText: string;
}

/**
 * Normalize LaTeX math delimiters outside fenced code blocks so remark-math v6
 * renders \[...\], \(...\), and single-line $$...$$ blocks cleanly as KaTeX.
 */
function normalizeMathDelimiters(markdown: string): string {
  if (!markdown) return '';

  const parts = markdown.split(/(```[\s\S]*?```)/g);
  return parts
    .map((part, idx) => {
      // Leave fenced code blocks untouched
      if (idx % 2 === 1) return part;

      let out = part;
      // Convert display \[ ... \] -> multi-line $$ ... $$
      out = out.replace(/\\\[([\s\S]*?)\\\]/g, (_m, inner: string) => {
        const trimmed = inner.trim();
        return `\n\n$$\n${trimmed}\n$$\n\n`;
      });

      // Convert inline \( ... \) -> $...$
      out = out.replace(/\\\(([\s\S]*?)\\\)/g, (_m, inner: string) => {
        return `$${inner.trim()}$`;
      });

      // Ensure single-line $$...$$ blocks sit on their own fenced display lines
      out = out.replace(/\$\$([^\n$]+?)\$\$/g, (_m, inner: string) => {
        const trimmed = inner.trim();
        return `\n\n$$\n${trimmed}\n$$\n\n`;
      });

      return out;
    })
    .join('');
}

function getClassList(node: HastNode): string[] {
  const cls = node.properties?.className;
  if (Array.isArray(cls)) return cls.map(String);
  if (typeof cls === 'string') return cls.split(/\s+/).filter(Boolean);
  return [];
}

function isMathCodeElement(node: HastNode): boolean {
  if (node.type !== 'element' || node.tagName !== 'code') return false;
  return getClassList(node).includes('language-math');
}

function extractPlainText(node: HastNode): string {
  if (node.type === 'text') return node.value ?? '';
  if (!node.children) return '';
  return node.children.map(extractPlainText).join('');
}

function collectSegments(node: HastNode, segments: VirtualSegment[], cursor: { pos: number }): void {
  if (!node.children) return;
  for (const child of node.children) {
    if (child.type === 'text') {
      const value = child.value ?? '';
      if (value.length > 0) {
        segments.push({
          kind: 'text',
          node: child,
          parent: node,
          start: cursor.pos,
          end: cursor.pos + value.length,
          rawText: value,
        });
        cursor.pos += value.length;
      }
      continue;
    }

    if (isMathCodeElement(child)) {
      const latex = extractPlainText(child);
      const isDisplay = getClassList(child).includes('math-display');
      const wrapped = isDisplay ? `$$${latex}$$` : `$${latex}$`;
      segments.push({
        kind: 'math',
        node: child,
        parent: node,
        start: cursor.pos,
        end: cursor.pos + wrapped.length,
        rawText: wrapped,
      });
      cursor.pos += wrapped.length;
      continue;
    }

    // Add virtual newline separator between block elements so cross-paragraph searches behave naturally
    if (
      child.type === 'element' &&
      (child.tagName === 'p' || child.tagName === 'li' || child.tagName === 'br' || child.tagName === 'tr')
    ) {
      collectSegments(child, segments, cursor);
      cursor.pos += 1;
      continue;
    }

    collectSegments(child, segments, cursor);
  }
}

function buildNormalizedIndexMap(fullText: string): { normalized: string; origIndices: number[] } {
  const chars: string[] = [];
  const origIndices: number[] = [];
  let prevSpace = false;

  for (let i = 0; i < fullText.length; i += 1) {
    const ch = fullText[i];
    if (/\s/.test(ch)) {
      if (!prevSpace && chars.length > 0) {
        chars.push(' ');
        origIndices.push(i);
        prevSpace = true;
      }
    } else {
      chars.push(ch.toLowerCase());
      origIndices.push(i);
      prevSpace = false;
    }
  }
  return { normalized: chars.join(''), origIndices };
}

function findQuoteRange(fullText: string, rawQuote: string): [number, number] | null {
  const trimmed = rawQuote.trim();
  if (trimmed.length < 4) return null;

  // Pass 1: exact case-insensitive match
  const lowerFull = fullText.toLowerCase();
  const directIdx = lowerFull.indexOf(trimmed.toLowerCase());
  if (directIdx !== -1) {
    return [directIdx, directIdx + trimmed.length];
  }

  // Pass 2: strip markdown emphasis/code markers and collapse whitespace
  const stripMd = (s: string): string =>
    s
      .replace(/(\*\*|__|~~|`)/g, '')
      .replace(/\s+/g, ' ')
      .trim()
      .toLowerCase();

  const target = stripMd(trimmed);
  if (target.length < 4) return null;

  const { normalized, origIndices } = buildNormalizedIndexMap(fullText);
  const normIdx = normalized.indexOf(target);
  if (normIdx !== -1) {
    const origStart = origIndices[normIdx];
    const lastCharIdx = normIdx + target.length - 1;
    const origEnd = (origIndices[lastCharIdx] ?? origStart) + 1;
    return [origStart, origEnd];
  }

  return null;
}

/**
 * Pure HAST rehype plugin executed BEFORE rehypeKatex so verbatim quotes highlight
 * cleanly with <mark> while keeping inline and display KaTeX math intact.
 */
function createRehypeHighlightQuote(quote: string) {
  return () => {
    return (tree: HastNode): void => {
      const segments: VirtualSegment[] = [];
      collectSegments(tree, segments, { pos: 0 });
      if (segments.length === 0) return;

      // Reconstruct virtual string aligned with segment start/end offsets
      let cursor = 0;
      const pieces: string[] = [];
      for (const seg of segments) {
        if (seg.start > cursor) {
          pieces.push(' '.repeat(seg.start - cursor));
          cursor = seg.start;
        }
        pieces.push(seg.rawText);
        cursor = seg.end;
      }
      const virtualText = pieces.join('');
      const matchRange = findQuoteRange(virtualText, quote);
      if (!matchRange) return;

      const [mStart, mEnd] = matchRange;

      // Track replacements per parent to avoid mutating arrays mid-iteration
      const replacementsByParent = new Map<HastNode, Map<HastNode, HastNode[]>>();

      for (const seg of segments) {
        const overlapStart = Math.max(seg.start, mStart);
        const overlapEnd = Math.min(seg.end, mEnd);
        if (overlapStart >= overlapEnd) continue;

        let parentMap = replacementsByParent.get(seg.parent);
        if (!parentMap) {
          parentMap = new Map<HastNode, HastNode[]>();
          replacementsByParent.set(seg.parent, parentMap);
        }

        if (seg.kind === 'math') {
          parentMap.set(seg.node, [
            {
              type: 'element',
              tagName: 'mark',
              properties: { className: ['veritrace-quote-mark'] },
              children: [seg.node],
            },
          ]);
        } else {
          const text = seg.node.value ?? '';
          const relStart = overlapStart - seg.start;
          const relEnd = overlapEnd - seg.start;
          const outNodes: HastNode[] = [];
          if (relStart > 0) {
            outNodes.push({ type: 'text', value: text.slice(0, relStart) });
          }
          outNodes.push({
            type: 'element',
            tagName: 'mark',
            properties: { className: ['veritrace-quote-mark'] },
            children: [{ type: 'text', value: text.slice(relStart, relEnd) }],
          });
          if (relEnd < text.length) {
            outNodes.push({ type: 'text', value: text.slice(relEnd) });
          }
          parentMap.set(seg.node, outNodes);
        }
      }

      for (const [parent, nodeMap] of replacementsByParent.entries()) {
        if (!parent.children) continue;
        const nextChildren: HastNode[] = [];
        for (const child of parent.children) {
          const replacement = nodeMap.get(child);
          if (replacement) {
            nextChildren.push(...replacement);
          } else {
            nextChildren.push(child);
          }
        }
        parent.children = nextChildren;
      }
    };
  };
}

export const MathMarkdown: React.FC<MathMarkdownProps> = ({
  content,
  highlightQuote,
  inline = false,
  className = '',
}) => {
  const normalized = useMemo(() => normalizeMathDelimiters(content), [content]);

  const rehypePlugins = useMemo(() => {
    const katexPlugin: [typeof rehypeKatex, { strict: boolean; throwOnError: boolean }] = [
      rehypeKatex,
      { strict: false, throwOnError: false },
    ];
    if (highlightQuote && highlightQuote.trim().length >= 4) {
      return [createRehypeHighlightQuote(highlightQuote), katexPlugin];
    }
    return [katexPlugin];
  }, [highlightQuote]);

  const wrapperClass = inline
    ? `math-markdown math-markdown-inline ${className}`
    : `math-markdown ${className}`;

  return (
    <div className={wrapperClass}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        rehypePlugins={rehypePlugins as any}
      >
        {normalized}
      </ReactMarkdown>
    </div>
  );
};
