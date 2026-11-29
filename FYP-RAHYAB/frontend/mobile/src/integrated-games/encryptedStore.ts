import type { KeyValueStore } from './valley/src/valley/services/storage';
import type { KV } from './apna-mela/src/logic/storage';
import type { SqliteKv } from '@/sync/sqliteOutbox';

export type EncryptedGameStore = KeyValueStore & KV;

export function encryptedGameStore(kv: SqliteKv, namespace: string): EncryptedGameStore {
  const prefix = `game:${namespace}:`;
  const key = (name: string) => `${prefix}${name}`;

  return {
    getItem: async (name) => kv.get<string>(key(name)),
    setItem: async (name, value) => kv.set(key(name), value),
    removeItem: async (name) => kv.deleteKeys([key(name)]),
    multiSet: async (pairs) =>
      kv.setMany(pairs.map(([name, value]): [string, unknown] => [key(name), value])),
    multiGet: async (names) => names.map((name) => [name, kv.get<string>(key(name))] as const),
    multiRemove: async (names) => kv.deleteKeys(names.map(key)),
    getAllKeys: async () => kv.keys(prefix).map((stored) => stored.slice(prefix.length)),
  };
}
