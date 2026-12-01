import { useState } from 'react'
import { PRODUCT_NAME, PRODUCT_SHORT_NAME } from '@/lib/product'
import { cn } from '@/lib/utils'

/** 始终使用当前透明产品图标；缺图时明确占位，不回退成旧品牌。 */
export function BrandMark({ size = 44, className }: { size?: number; className?: string }) {
  const [failed, setFailed] = useState(false)
  const label = `${PRODUCT_NAME} (${PRODUCT_SHORT_NAME})`
  return failed ? (
    <span role="img" aria-label={`${label} · 图标暂不可用`} style={{ width: size, height: size }}
      className={cn('grid shrink-0 place-items-center font-sans text-xs font-semibold text-brand', className)}>AP</span>
  ) : (
    <img src="/apap-icon.png" width={size} height={size} alt={label}
      className={cn('object-contain', className)} draggable={false} onError={() => setFailed(true)} />
  )
}
