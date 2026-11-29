import { useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, View } from 'react-native';
import { useAppState } from '@/state/AppState';
import { getKv } from '@/sync/runtime';
import { encryptedGameStore } from '@/integrated-games/encryptedStore';
import { content } from '@/integrated-games/apna-mela/src/logic/content';
import { MemoryKV, type KV } from '@/integrated-games/apna-mela/src/logic/storage';
import { scoreRiasec } from '@/integrated-games/apna-mela/src/logic/riasec';
import type { RiasecRecord } from '@/integrated-games/apna-mela/src/logic/session';
import { emitInterestProfile, RIASEC_TYPES } from '../interestProfile.ts';
import { CONTRACT_VERSION, type GameModule, type GameModuleProps } from '../contract.ts';
import { ApnaMelaApp } from './apnaMelaApp.tsx';

function ApnaMelaModule({ context, host }: GameModuleProps) {
  const { session } = useAppState();
  const studentId = session?.studentId;
  const consentState = session?.consentState;
  const [storage, setStorage] = useState<KV | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const ended = useRef(false);
  const error = !studentId
    ? 'Sign in before starting Apna Mela.'
    : !context.practice && consentState !== 'granted'
      ? 'Please finish the family consent step before playing.'
      : loadError;

  useEffect(() => {
    let active = true;
    if (!studentId || (!context.practice && consentState !== 'granted')) {
      return () => {
        active = false;
      };
    }

    const open = async () => {
      const next = context.practice
        ? new MemoryKV()
        : encryptedGameStore(await getKv(), `apna-mela:${studentId}`);
      if (active) setStorage(next);
    };
    void open().catch((cause: unknown) => {
      if (active) setLoadError(`Apna Mela could not open: ${String(cause)}`);
    });
    return () => {
      active = false;
    };
  }, [consentState, context.practice, studentId]);

  const onComplete = useCallback((record: RiasecRecord) => {
    if (ended.current) return;
    ended.current = true;
    const report = scoreRiasec(record, content.what, content.stalls, content.assessment.riasec);
    const scores = Object.fromEntries(
      RIASEC_TYPES.map((type) => [type, report.bars[type] * 100]),
    ) as Record<(typeof RIASEC_TYPES)[number], number>;
    emitInterestProfile(host, 'apna-mela', 'apna-mela-riasec-1.0.0', report.answered > 0, scores);
    host.finish({ completed: true });
  }, [host]);

  if (error) {
    return (
      <View style={styles.message}>
        <Text style={styles.error}>{error}</Text>
      </View>
    );
  }
  if (!storage) {
    return (
      <View style={styles.message}>
        <ActivityIndicator size="large" color="#315e50" />
      </View>
    );
  }
  return <ApnaMelaApp storage={storage} onComplete={onComplete} />;
}

export const apnaMela: GameModule = {
  id: 'apna-mela',
  version: '1.0.0',
  kind: 'activity',
  measures: ['interests'],
  title: 'Apna Mela',
  contract: CONTRACT_VERSION,
  fullScreen: true,
  Screen: ApnaMelaModule,
};

const styles = StyleSheet.create({
  message: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24 },
  error: { color: '#7c3029', fontSize: 18, textAlign: 'center' },
});
