import { useState } from 'react'
import type { Finding, Step } from '../api'

function CopyButton({ text }: { text: string }) {
  const [label, setLabel] = useState('copy')
  const flash = (s: string) => { setLabel(s); setTimeout(() => setLabel('copy'), 1200) }
  // clipboard is undefined on non-localhost http and rejects when the page is unfocused: say so instead of failing silently
  const copy = () => navigator.clipboard ? navigator.clipboard.writeText(text).then(() => flash('copied ✓'), () => flash('copy failed')) : flash('copy failed')
  return <button onClick={copy} title="Copy to clipboard"
    className="rounded border border-slate-700 bg-slate-800 px-1.5 text-[10px] text-slate-300 hover:bg-slate-700">{label}</button>
}

/** Collapsible JSON tree: objects/arrays fold, depth >= `open` starts folded. */
function Node({ k, v, depth, open }: { k?: string; v: unknown; depth: number; open: number }) {
  const key = k !== undefined && <span className="text-sky-300">{k}: </span>
  if (v === null || typeof v !== 'object') {
    const cls = typeof v === 'string' ? 'text-emerald-300' : typeof v === 'number' ? 'text-amber-300' : 'text-violet-300'
    return <div className="pl-3">{key}<span className={cls}>{JSON.stringify(v)}</span></div>
  }
  const entries = Array.isArray(v) ? v.map((x, i) => [String(i), x] as const) : Object.entries(v)
  const [b0, b1] = Array.isArray(v) ? ['[', ']'] : ['{', '}']
  if (entries.length === 0) return <div className="pl-3">{key}<span className="text-slate-500">{b0}{b1}</span></div>
  return (
    <details open={depth < open} className="pl-3">
      <summary className="cursor-pointer select-none text-slate-400 marker:text-slate-600">
        {key}{b0}<span className="text-slate-600"> {entries.length} {Array.isArray(v) ? 'items' : 'keys'} </span>{b1}
      </summary>
      {entries.map(([ck, cv]) => <Node key={ck} k={ck} v={cv} depth={depth + 1} open={open} />)}
    </details>
  )
}

export function Json({ v, label }: { v: unknown; label?: string }) {
  const text = typeof v === 'string' ? v : JSON.stringify(v, null, 2) ?? 'undefined'
  return (
    <div className="rounded border border-slate-800 bg-slate-900/80">
      <div className="flex items-center gap-2 border-b border-slate-800 px-2 py-0.5">
        {label && <span className="text-[10px] uppercase tracking-wide text-slate-500">{label}</span>}
        <span className="ml-auto" /><CopyButton text={text} />
      </div>
      <div className="max-h-96 overflow-auto p-2 font-mono text-[11px] text-slate-300">
        {typeof v === 'object' && v !== null ? <div className="-ml-3"><Node v={v} depth={0} open={2} /></div> : <pre>{text}</pre>}
      </div>
    </div>
  )
}

/** LLM decision / MCP tool payload inspector. */
export default function StepInspector({ step, findings, isRoot }: { step: Step; findings: Finding[]; isRoot: boolean }) {
  const [tab, setTab] = useState<'summary' | 'request' | 'response' | 'meta'>('summary')
  const s = step.summary
  return (
    <div className="space-y-2 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-slate-500">#{step.seq}</span>
        <span className="text-sm font-semibold text-slate-100">{step.kind === 'llm' ? `${step.provider} ${step.endpoint}` : step.tool_name ?? step.endpoint}</span>
        {isRoot && <span className="rounded bg-red-600 px-1 text-[10px] font-bold text-white">ROOT CAUSE</span>}
        {step.replayed && <span className="rounded bg-slate-700 px-1">replayed</span>}
        {step.stream && <span className="rounded bg-sky-800 px-1">SSE</span>}
        <span className="text-slate-500">{step.latency_ms.toFixed(0)} ms{step.ttft_ms != null && ` · TTFT ${step.ttft_ms.toFixed(0)} ms`}
          {step.usage && ` · ${step.usage.input_tokens}→${step.usage.output_tokens} tok`}</span>
      </div>
      {findings.map((f, i) => (
        <div key={i} className={`rounded border p-2 ${f.severity === 'error' ? 'border-red-700 bg-red-950/40' : 'border-amber-700 bg-amber-950/30'}`}>
          <b className={f.severity === 'error' ? 'text-red-300' : 'text-amber-300'}>{f.code}</b> <span className="text-slate-400">{f.mast}</span>
          <div>{f.message}</div>
        </div>
      ))}
      <div className="flex gap-1 border-b border-slate-800">
        {(['summary', 'request', 'response', 'meta'] as const).map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-2 py-1 ${tab === t ? 'border-sky-400 text-sky-300' : 'border-transparent text-slate-400 hover:text-slate-200'}`}>{t}</button>
        ))}
      </div>
      {tab === 'summary' && (
        <div className="space-y-2">
          {step.system && <Json label="system prompt" v={step.system} />}
          {s.tool_calls && s.tool_calls.length > 0 && <Json label="tool calls" v={s.tool_calls} />}
          {s.text && <Json label={step.kind === 'mcp' ? 'tool output' : 'text'} v={s.text} />}
          {step.kind === 'mcp' && <Json label="params" v={(step.request as { params?: unknown })?.params} />}
          {step.error && <div className="text-red-400">error: {step.error}</div>}
        </div>
      )}
      {tab === 'request' && <Json v={step.request} />}
      {tab === 'response' && <Json v={step.response} />}
      {tab === 'meta' && <Json v={step.meta} />}
    </div>
  )
}
