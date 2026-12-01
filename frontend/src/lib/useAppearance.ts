import { useEffect } from 'react'
import { useUi } from '@/stores/ui'
import { useAppearance, useUiPreferences } from './queries'

/** 后端稳定偏好优先于 WebView 的临时缓存；最近路线只接受真实执行回执。 */
export function useUiPreferencesSync() {
  const query = useUiPreferences()
  const apply = useUi(s => s.applyPreferences)
  useEffect(() => {
    if (query.data) apply(query.data.preferences)
    else if (query.isError) useUi.setState({ preferencesReady: true })
  }, [query.data, query.isError, apply])
}

/** localStorage 只在首帧作缓存；后端返回后以其设置覆盖。 */
export function useAppearanceSync() {
  const query = useAppearance()
  const { theme, palette, reducedMotion, applyAppearance } = useUi()
  useEffect(() => {
    if (query.data) applyAppearance(query.data.settings)
  }, [query.data, applyAppearance])
  useEffect(() => {
    const systemTheme = window.matchMedia('(prefers-color-scheme: dark)')
    const systemMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
    const apply = () => {
      const root = document.documentElement
      const dark = theme === 'dark' || (theme === 'auto' && systemTheme.matches)
      root.classList.toggle('dark', dark)
      root.dataset.palette = palette
      root.dataset.motion = reducedMotion || systemMotion.matches ? 'reduced' : 'full'
    }
    apply()
    systemTheme.addEventListener('change', apply)
    systemMotion.addEventListener('change', apply)
    return () => {
      systemTheme.removeEventListener('change', apply)
      systemMotion.removeEventListener('change', apply)
    }
  }, [theme, palette, reducedMotion])
}
