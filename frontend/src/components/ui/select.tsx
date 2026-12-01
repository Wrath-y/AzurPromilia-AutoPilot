import type { ReactNode } from 'react'
import { Check, ChevronDown } from 'lucide-react'
import { Select as SelectPrimitive } from 'radix-ui'
import { cn } from '@/lib/utils'

/** 简化版 Select：options 为字符串数组时直接用，复杂场景再拆成 shadcn 的完整组合件。 */
export function Select({
  value,
  onValueChange,
  options,
  placeholder,
  className,
  disabled,
  'aria-label': ariaLabel,
}: {
  value: string | undefined
  onValueChange: (v: string) => void
  options: { value: string; label: string; content?: ReactNode; disabled?: boolean }[] | string[]
  placeholder?: string
  className?: string
  disabled?: boolean
  'aria-label'?: string
}) {
  const items: { value: string; label: string; content?: ReactNode; disabled?: boolean }[] =
    options.map((o) => (typeof o === 'string' ? { value: o, label: o } : o))
  return (
    <SelectPrimitive.Root value={value} onValueChange={onValueChange} disabled={disabled}>
      <SelectPrimitive.Trigger
        aria-label={ariaLabel}
        className={cn(
          'flex h-9 w-full items-center justify-between gap-2 rounded-lg border bg-card px-3 text-sm',
          'transition-colors outline-none hover:bg-muted/60 focus-visible:ring-[3px] focus-visible:ring-ring',
          'disabled:cursor-not-allowed disabled:opacity-50 data-[placeholder]:text-muted-foreground',
          className,
        )}
      >
        <span className="truncate">
          <SelectPrimitive.Value placeholder={placeholder} />
        </span>
        <SelectPrimitive.Icon>
          <ChevronDown className="size-4 opacity-60" />
        </SelectPrimitive.Icon>
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Content
          position="popper"
          sideOffset={4}
          className={cn(
            // 与 Popover 同层：地图浮层是 z-[500]、Leaflet 面板到 ~1000，z-50 会被压在地图下。
            'z-[1000] max-h-[min(var(--radix-select-content-available-height),360px)] min-w-[var(--radix-select-trigger-width)]',
            'overflow-hidden rounded-xl border bg-popover p-1 text-popover-foreground shadow-xl',
          )}
        >
          <SelectPrimitive.Viewport>
            {items.map((it) => (
              <SelectPrimitive.Item
                key={it.value}
                value={it.value}
                disabled={it.disabled}
                className={cn(
                  'relative flex h-8 cursor-default items-center rounded-lg pr-8 pl-2.5 text-sm outline-none',
                  'data-[highlighted]:bg-muted data-[state=checked]:text-primary data-[disabled]:pointer-events-none data-[disabled]:opacity-50',
                )}
              >
                <SelectPrimitive.ItemText>{it.content ?? it.label}</SelectPrimitive.ItemText>
                <SelectPrimitive.ItemIndicator className="absolute right-2">
                  <Check className="size-4" />
                </SelectPrimitive.ItemIndicator>
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  )
}
