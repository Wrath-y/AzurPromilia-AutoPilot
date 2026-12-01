import { create } from 'zustand'
import type { Route, WorldPoint } from '@/lib/types'

export interface TrackPreview { route: Route; before: WorldPoint[]; after: WorldPoint[][] }
export const useTrackPreview = create<{ preview: TrackPreview | null; set: (value: TrackPreview | null) => void }>(
  set => ({ preview: null, set: preview => set({ preview }) }),
)
