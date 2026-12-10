import { useState } from 'react'
import type { BranchDiffData, DiffRow } from '../api'

const Cell = ({ s }: { s: DiffRow['a'] }) => s
  ? <div className={s.replayed ? 'opacity-60' : ''} title={s.text || s.title}>
      <div className="truncate"><span className="mr-1 text-[10px] uppercase text-slate-500">{s.kind}</span>{s.title}</div>
      {s.text && s.text !== s.title && <div className="truncate text-slate-500">{s.text.slice(0, 160)}</div>}
    </div>
  : <div className="italic text-slate-600">—</div>

/** Parent vs fork, aligned by step, with the structured field diff of changed steps. */
export default function BranchDiff({ data }: { data: BranchDiffData }) {
  const [open, setOpen] = useState<number | null>(data.first_divergence)
  return (
    <div className="text-xs">
      <div className="mb-3 flex flex-wrap items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2 text-slate-400">
        <span>parent <b className="text-slate-200">{data.a}</b></span><span>vs</span><span>fork <b className="text-violet-300">{data.b}</b></span>
        <span className="ml-auto">first divergence at step <b className="text-violet-300">{data.first_divergence ?? 'none'}</b>
          {' '}· {data.rows.filter(r => r.changed).length} changed step(s)</span>
      </div>
      <div className="grid grid-cols-[3rem_minmax(0,1fr)_minmax(0,1fr)] gap-x-2">
        <div className="text-[10px] uppercase tracking-wider text-slate-500">step</div><div className="text-[10px] uppercase tracking-wider text-slate-500">parent</div><div className="text-[10px] uppercase tracking-wider text-slate-500">fork</div>
        {data.rows.map(r => (
          <div key={r.seq} className="contents">
            <button onClick={() => setOpen(open === r.seq ? null : r.seq)}
              className={`py-1 text-right font-mono ${r.changed ? 'text-amber-300' : 'text-slate-500'}`}>{r.changed ? '≠' : '='} {r.seq}</button>
            <div className={`border-t border-slate-800 py-1 ${r.changed ? 'bg-red-950/30' : ''}`}><Cell s={r.a} /></div>
            <div className={`border-t border-slate-800 py-1 ${r.changed ? 'bg-emerald-950/30' : ''}`}><Cell s={r.b} /></div>
            {open === r.seq && r.diff.length > 0 && (
              <div className="col-span-3 mb-2 rounded bg-slate-900 p-2 font-mono text-[11px] break-all">
                {r.diff.map((d, i) => (
                  <div key={i} className="border-b border-slate-800 py-0.5">
                    <div className="text-slate-400">{d.path}</div>
                    <div className="text-red-300">- {JSON.stringify(d.recorded)}</div>
                    <div className="text-emerald-300">+ {JSON.stringify(d.live)}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
