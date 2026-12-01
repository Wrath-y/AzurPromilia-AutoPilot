import { Construction } from 'lucide-react'
import { Panel } from '@/components/shell/Panel'

/** 尚未实现的任务面板。task 指向 docs/frontend/TASKS.md 的任务编号。 */
export function PlaceholderPanel({ title, task, points }: { title: string; task: string; points: string[] }) {
  return (
    <Panel title={title} subtitle={`待实现 · TASKS.md ${task}`}>
      <div className="rounded-xl border border-dashed p-5">
        <Construction className="mb-3 size-6 text-muted-foreground" />
        <ul className="flex list-disc flex-col gap-1.5 pl-4 text-[13px] text-muted-foreground">
          {points.map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
      </div>
    </Panel>
  )
}
