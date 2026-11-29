// Where the week loop keeps its place on the phone (FR-15): week progress and each step's saved module
// state, per student, in the encrypted local database (sync/sqliteOutbox.ts, the kv table). Shared phones
// keep each student's place apart.

import type { JsonValue } from './contract.ts';
import type { SaveStore } from './run.ts';
import { GAME_PLAN } from './gamePlan.ts';
import { fitProgress, type Progress, type WeekPlan } from './weekLoop.ts';

type Kv = {
  get<T>(key: string): T | null;
  set(key: string, value: unknown): void;
};

export const ACTIVE_PLAN: WeekPlan = GAME_PLAN;

export function loadProgress(kv: Kv, studentId: string, plan: WeekPlan = ACTIVE_PLAN): Progress {
  const saved = kv.get<Progress>(`progress:${studentId}`);
  if (saved?.planId === 'sample-2026.11.0') {
    const prologueDone = saved.completedWeeks.includes(0);
    return {
      ...fitProgress(plan, null),
      weekIndex: prologueDone ? 1 : 0,
      completedWeeks: prologueDone ? [0] : [],
    };
  }
  return fitProgress(plan, saved);
}

export function saveProgress(kv: Kv, studentId: string, progress: Progress): void {
  kv.set(`progress:${studentId}`, progress);
}

/** A module's saved state for one student and one step. */
export function moduleStore(kv: Kv, studentId: string): SaveStore {
  return {
    load: (key: string) => kv.get<JsonValue>(`module:${studentId}:${key}`),
    save: (key: string, state: JsonValue) => kv.set(`module:${studentId}:${key}`, state),
  };
}
