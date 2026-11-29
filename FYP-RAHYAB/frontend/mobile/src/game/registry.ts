// Every game module in the app. Adding a module is one import and one line here: the week loop, the
// outbox and the results never change for it (NFR-52). The game lab lists exactly these.

import type { GameModule } from './contract.ts';
import { inkStory } from './modules/inkStory.tsx';
import { valleyExplorer } from './modules/valleyExplorer.tsx';
import { apnaMela } from './modules/apnaMela.tsx';

export const GAME_MODULES: GameModule[] = [inkStory, valleyExplorer, apnaMela];

export function findModule(id: string): GameModule | undefined {
  return GAME_MODULES.find((m) => m.id === id);
}
