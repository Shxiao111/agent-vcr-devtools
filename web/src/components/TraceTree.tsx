import type { Finding, Step, TraceRow } from '../api'

/** Left sidebar: traces as a fork DAG (children indented under their parent). */
export function TraceList({ traces, selected, onSelect, hits }: {
  traces: TraceRow[]; selected: string | null; onSelect: (id: string) => void; hits?: Map<string, number>
}) {
  const ids = new Set(traces.map(t => t.id))
  const kids = new Map<string, TraceRow[]>()
  for (const t of traces) {
    const p = t.parent_id && ids.has(t.parent_id) ? t.parent_id : ''
    kids.set(p, [...(kids.get(p) ?? []), t])
  }
  const render = (t: TraceRow, depth: number): React.ReactNode => (
    <div key={t.id}>
      <button onClick={() => onSelect(t.id)} style={{ paddingLeft: 8 + depth * 14 }}
        className={`w-full text-left py-1.5 pr-2 text-xs border-l-2 hover:bg-slate-800 ${selected === t.id ? 'bg-slate-800 border-sky-400' : 'border-transparent'}`}>
        <div className="flex items-center gap-1.5">
          {depth > 0 && <span className="text-violet-400" title={`fork @ step ${t.fork_step} (${t.fork_mode})`}>⑂{t.fork_step}</span>}
          <span className="truncate font-medium text-slate-200">{t.name || t.id}</span>
          <span className="ml-auto flex shrink-0 gap-1">
            {!!hits?.get(t.id) && <span title="search hits" className="rounded-full bg-yellow-500/80 px-1.5 text-[10px] text-slate-950">{hits.get(t.id)}</span>}
            {!!t.findings && <span title="diagnosis findings" className="rounded-full bg-red-600 px-1.5 text-[10px] text-white">{t.findings}</span>}
          </span>
        </div>
        <div className="text-slate-500">{t.id} · {t.steps} steps · {t.llm_steps} LLM / {t.mcp_steps} MCP · {t.status}</div>
      </button>
      {(kids.get(t.id) ?? []).map(c => render(c, depth + 1))}
    </div>
  )
  return <div>{(kids.get('') ?? []).map(t => render(t, 0))}</div>
}

const KIND_STYLE: Record<string, string> = {
  llm: 'bg-sky-500/15 text-sky-300 border-sky-500/40',
  mcp: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  alert: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  message: 'bg-slate-500/15 text-slate-300 border-slate-500/40',
}

/** Step timeline: LLM decisions vs MCP tool steps, red dots for findings, root-cause highlight, fork point marker. */
export function Timeline({ steps, findings, rootStep, forkStep, selected, onSelect, hits }: {
  steps: Step[]; findings: Finding[]; rootStep: number | null; forkStep: number | null; selected: number | null; onSelect: (seq: number) => void
  hits?: Set<number>
}) {
  const bySeq = new Map<number, Finding[]>()
  for (const f of findings) bySeq.set(f.step, [...(bySeq.get(f.step) ?? []), f])
  return (
    <ol className="relative space-y-1">
      {steps.map(s => {
        const fs = bySeq.get(s.seq) ?? []
        const label = s.kind === 'llm' ? 'LLM' : s.kind === 'mcp' ? (s.tool_name ? 'TOOL' : 'MCP') : s.kind.toUpperCase()
        return (
          <li key={s.id}>
            {forkStep === s.seq && <div className="my-1 text-[10px] uppercase tracking-wide text-violet-400">── fork point: live from here ──</div>}
            <button onClick={() => onSelect(s.seq)}
              className={`flex w-full items-center gap-2 rounded border px-2 py-1.5 text-left text-xs hover:bg-slate-800
                ${selected === s.seq ? 'border-sky-400 bg-slate-800' : 'border-slate-800'}
                ${rootStep === s.seq ? 'bg-red-950/40 ring-2 ring-red-500' : ''} ${hits?.has(s.seq) ? 'border-l-4 border-l-yellow-400' : ''} ${s.replayed ? 'opacity-60' : ''}`}>
              <span className="w-7 shrink-0 text-right font-mono text-slate-500">{s.seq}</span>
              <span className={`w-12 shrink-0 rounded border px-1 text-center text-[10px] font-semibold ${KIND_STYLE[s.kind]}`}>{label}</span>
              {rootStep === s.seq && <span className="shrink-0 rounded bg-red-600 px-1 text-[10px] font-bold text-white">ROOT</span>}
              <span className="truncate">{s.summary.title}</span>
              {s.is_write && <span className="shrink-0 rounded bg-orange-600/30 px-1 text-[10px] text-orange-300">write</span>}
              {!!s.meta.blocked && <span className="shrink-0 rounded bg-slate-600 px-1 text-[10px]">frozen</span>}
              {!!s.meta.edited && <span className="shrink-0 rounded bg-violet-600 px-1 text-[10px]">edited</span>}
              {(s.error || s.summary.is_error) && <span className="shrink-0 text-red-400" title={s.error ?? ''}>✗</span>}
              <span className="ml-auto flex shrink-0 items-center gap-1">
                {s.replayed && <span className="text-[10px] text-slate-500">replay</span>}
                {fs.map((f, i) => <span key={i} title={`${f.code}: ${f.message}`} className={`h-2.5 w-2.5 rounded-full ${f.severity === 'error' ? 'bg-red-500' : 'bg-amber-400'}`} />)}
              </span>
            </button>
          </li>
        )
      })}
    </ol>
  )
}
