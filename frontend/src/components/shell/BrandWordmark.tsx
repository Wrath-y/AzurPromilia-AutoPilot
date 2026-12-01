import { cn } from '@/lib/utils'
import { PRODUCT_WORDMARK } from '@/lib/product'

/** 沿用原版系统字体与紧凑字重，只以相近品牌色区分两行。 */
export function BrandWordmark({ className, large = false }: { className?: string; large?: boolean }) {
  return (
    <div
      role="img"
      aria-label={PRODUCT_WORDMARK.join(' / ')}
      className={cn('font-sans font-semibold tracking-tight leading-tight', large ? 'text-xl' : 'text-base', className)}
    >
      <div aria-hidden="true" className="text-brand">{PRODUCT_WORDMARK[0]}</div>
      <div aria-hidden="true" className="text-[color:var(--brand-secondary)]">{PRODUCT_WORDMARK[1]}</div>
    </div>
  )
}
