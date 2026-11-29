// The practice prologue remains the existing sample Ink scene. The scored weeks are the two complete
// source-game campaigns; the app records a week only after the student reaches each game's results.

import type { WeekPlan } from './weekLoop.ts';

export const GAME_PLAN: WeekPlan = {
  id: 'rahyaab-games-2026.11.0',
  minutesPerStep: 35,
  weeks: [
    {
      week: 0,
      practice: true,
      steps: [{ id: 'w0s1', module: 'ink-story', params: { story: 'sample', knot: 'prologue' } }],
    },
    {
      week: 1,
      practice: false,
      steps: [{ id: 'w1-valley-explorer', module: 'valley-explorer' }],
    },
    {
      week: 2,
      practice: false,
      steps: [{ id: 'w2-apna-mela', module: 'apna-mela' }],
    },
  ],
};
