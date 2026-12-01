import type { ConfigSchema, ConfigWriteResponse } from './types'

export type ConfigValue = unknown | ((current: unknown) => unknown)
export type ConfigChange = { kind: 'set'; key: string; value: ConfigValue } | { kind: 'reset'; key?: string }
type WriteResult = ConfigWriteResponse
interface Job {
  change: ConfigChange
  resolve: (result: WriteResult) => void
  reject: (error: unknown) => void
}

function apply(schema: ConfigSchema, change: ConfigChange): ConfigSchema {
  let found = change.kind === 'reset' && change.key === undefined
  const categories = schema.categories?.map((category) => ({
    ...category,
    items: category.items.map((item) => {
      if (change.key !== undefined && item.key !== change.key) return item
      found = true
      const value =
        change.kind === 'reset'
          ? item.default
          : typeof change.value === 'function'
            ? change.value(item.value)
            : change.value
      return { ...item, value }
    }),
  }))
  if (!found) throw new Error('配置项尚未就绪，请稍后重试')
  return { ...schema, categories }
}

/** 跨控件共用一个队列；只在已确认的配置上提交，失败后重新合并后续用户操作。 */
export class ConfigWriteQueue {
  private confirmed?: ConfigSchema
  private jobs: Job[] = []
  private draining = false

  constructor(
    private read: () => ConfigSchema | undefined,
    private publish: (schema: ConfigSchema) => void,
    private send: (change: ConfigChange) => Promise<WriteResult>,
    private idle: () => void,
  ) {}

  receive(schema: ConfigSchema): ConfigSchema {
    // 写入期间的旧读取不能覆盖尚未提交的选择；队列清空后再读取服务端最终值。
    if (!this.jobs.length) this.confirmed = schema
    return this.project() ?? schema
  }

  enqueue(change: ConfigChange): Promise<WriteResult> {
    if (!this.jobs.length) this.confirmed = this.read()
    if (!this.confirmed?.ready) return Promise.reject(new Error('任务配置尚未就绪'))
    try {
      apply(this.project()!, change)
    } catch (error) {
      return Promise.reject(error)
    }
    return new Promise((resolve, reject) => {
      this.jobs.push({ change, resolve, reject })
      this.publish(this.project()!)
      void this.drain()
    })
  }

  private project(): ConfigSchema | undefined {
    return this.confirmed && this.jobs.reduce((schema, job) => apply(schema, job.change), this.confirmed)
  }

  private async drain() {
    if (this.draining) return
    this.draining = true
    while (this.jobs.length) {
      const job = this.jobs[0]
      try {
        const next = apply(this.confirmed!, job.change)
        const change =
          job.change.kind === 'set'
            ? {
                ...job.change,
                value: next
                  .categories!.flatMap((category) => category.items)
                  .find((item) => item.key === job.change.key)!.value,
              }
            : job.change
        const result = await this.send(change)
        if (!result.ok) throw new Error(result.error ?? '配置未保存')
        this.confirmed = result.schema ?? next
        this.jobs.shift()
        this.publish(this.project()!)
        job.resolve(result)
      } catch (error) {
        this.jobs.shift()
        this.publish(this.project()!)
        job.reject(error)
      }
    }
    this.draining = false
    this.idle()
  }
}
