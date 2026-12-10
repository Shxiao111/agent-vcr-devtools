import { useEffect, useRef, useState } from 'react'
import type { Edits, ForkResult, Step } from '../api'

/** Root-cause jump: which step to pre-fill, why, and a nonce so re-clicking re-applies it. */
export type Prefill = { seq: number; hint: string; n: number }

/** Edit step k (system prompt / tool output / model) and fork a child branch from it. */
export default function ForkEditor({ step, steps, hasAgent, onFork, prefill }: {
  step: Step; steps: Step[]; hasAgent: boolean; onFork: (mode: string, edits: Edits, allowWrites: boolean) => Promise<ForkResult>
  prefill: Prefill | null
}) {
  const lastLlm = [...steps].reverse().find(s => s.kind === 'llm' && s.seq <= step.seq) ?? steps.find(s => s.kind === 'llm')
  const [mode, setMode] = useState<'standalone' | 'hybrid'>('standalone')
  const [sys, setSys] = useState('')
  const [tool, setTool] = useState('')
  const [model, setModel] = useState('')
  const [use, setUse] = useState({ sys: false, tool: false, model: false })
  const [allowWrites, setAllowWrites] = useState(false)
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<ForkResult | null>(null)
  const [err, setErr] = useState('')
  const toolEditable = step.kind === 'mcp' && !!step.tool_name || step.kind === 'llm'
  const ref = useRef<HTMLDivElement>(null)
  const hint = prefill?.seq === step.seq ? prefill.hint : ''

  useEffect(() => {
    setSys(lastLlm?.system ?? '')
    setTool(step.kind === 'mcp' ? step.summary.text : '')
    setModel(((lastLlm?.request as { model?: string })?.model) ?? '')
    // root-cause jump: open the most likely edit (the bad tool output, else the system prompt) ready to change
    const pre = prefill?.seq === step.seq
    setUse({ sys: pre && step.kind !== 'mcp', tool: pre && step.kind === 'mcp' && !!step.tool_name, model: false }); setRes(null); setErr('')
    if (pre) ref.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [step.id, prefill?.n])  // eslint-disable-line react-hooks/exhaustive-deps

  const go = async () => {
    const edits: Edits = {}
    if (use.sys) edits.system_prompt = sys
    if (use.tool) edits.tool_output = tool
    if (use.model) edits.model = model
    setBusy(true); setErr(''); setRes(null)
    try { setRes(await onFork(mode, edits, allowWrites)) } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  const box = 'w-full rounded bg-slate-900 p-2 font-mono text-[11px] text-slate-200 border border-slate-700 focus:border-sky-500 outline-none'
  return (
    <div ref={ref} className="space-y-2 rounded-lg border border-violet-900/60 bg-violet-950/10 p-3 text-xs">
      <div className="text-sm font-semibold text-violet-300">⑂ Time-Travel Fork from step {step.seq}</div>
      {hint && <div className="rounded border border-red-800 bg-red-950/40 p-2 text-red-200"><b>Root cause:</b> {hint}</div>}
      <div className="flex gap-3">
        {(['standalone', 'hybrid'] as const).map(m => (
          <label key={m} className="flex items-center gap-1">
            <input type="radio" checked={mode === m} onChange={() => setMode(m)} disabled={m === 'hybrid' && !hasAgent} />{m}
          </label>
        ))}
      </div>
      <p className="text-slate-500">
        {mode === 'standalone'
          ? 'Standalone: steps < k copied from the cassette; agentvcr\'s built-in tool-calling loop continues live (no host restart). It does not see your agent\'s private memory or custom control flow.'
          : 'Hybrid Checkpoint: re-runs your agent process; steps < k answered instantly from the cassette, the edit injected at k, then live. Your agent rebuilds its own memory state.'}
        {' '}Write tools after k are frozen.
      </p>
      <label className="flex items-center gap-1"><input type="checkbox" checked={use.sys} onChange={e => setUse({ ...use, sys: e.target.checked })} />system prompt</label>
      {use.sys && <textarea className={box} rows={5} value={sys} onChange={e => setSys(e.target.value)} />}
      {toolEditable && <>
        <label className="flex items-center gap-1"><input type="checkbox" checked={use.tool} onChange={e => setUse({ ...use, tool: e.target.checked })} />
          {step.kind === 'mcp' ? `tool output of ${step.tool_name}` : 'last tool result in this request'}</label>
        {use.tool && <textarea className={box} rows={5} value={tool} onChange={e => setTool(e.target.value)} />}
      </>}
      <label className="flex items-center gap-1"><input type="checkbox" checked={use.model} onChange={e => setUse({ ...use, model: e.target.checked })} />model</label>
      {use.model && <input className={box} value={model} onChange={e => setModel(e.target.value)} />}
      <label className="flex items-center gap-1 text-orange-300"><input type="checkbox" checked={allowWrites} onChange={e => setAllowWrites(e.target.checked)} />allow real write tools (side effects!)</label>
      <button disabled={busy} onClick={go} className="rounded bg-violet-600 px-3 py-1 font-semibold hover:bg-violet-500 disabled:opacity-50">{busy ? 'forking…' : 'Fork & run'}</button>
      {err && <div className="text-red-400">{err}</div>}
      {res && <div className="rounded border border-violet-700 bg-violet-950/40 p-2">
        child <b>{res.child_id}</b> in {(res.elapsed_ms / 1000).toFixed(2)} s · prefix replayed {res.prefix_replayed} (live in prefix: {res.prefix_live_calls})
        · live LLM {res.live_llm_calls} · live tools {res.live_tool_calls} · frozen writes {res.blocked_writes}
        {res.output && <pre className="mt-1 text-slate-300">{res.output}</pre>}
      </div>}
    </div>
  )
}
