import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, View } from 'react-native';

import { useAppState } from '@/state/AppState';
import { getKv } from '@/sync/runtime';
import { encryptedGameStore } from '@/integrated-games/encryptedStore';
import {
  MemoryEventSink,
  MemoryStore,
  ValleyExplorer as ValleyExplorerGame,
  type AssessmentOutput,
  type RahYaabHostAdapter,
} from '@/integrated-games/valley/src/valley';
import { emitInterestProfile } from '../interestProfile.ts';
import { CONTRACT_VERSION, type GameModule, type GameModuleProps } from '../contract.ts';

function ValleyExplorerModule({ context, host }: GameModuleProps) {
  const { session } = useAppState();
  const studentId = session?.studentId;
  const consentState = session?.consentState;
  const [adapter, setAdapter] = useState<RahYaabHostAdapter | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const output = useRef<AssessmentOutput | null>(null);
  const ended = useRef(false);
  const error = !studentId
    ? 'Sign in before starting Valley Explorer.'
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
      const store = context.practice
        ? new MemoryStore()
        : encryptedGameStore(await getKv(), `valley-explorer:${studentId}`);
      if (!active) return;
      setAdapter({
        studentId,
        consentGranted: context.practice || consentState === 'granted',
        language: 'en',
        mode: 'student',
        storage: store,
        eventSink: new MemoryEventSink(),
        onComplete: (result) => {
          output.current = result;
        },
        onExit: () => {
          if (ended.current) return;
          ended.current = true;
          const result = output.current;
          if (result) {
            const profile = result.eligible_outputs.riasec;
            emitInterestProfile(
              host,
              'valley-explorer',
              result.riasec.model_version,
              profile?.available ?? false,
              profile?.scores ?? result.riasec.scores,
            );
            host.finish({ completed: true });
          } else {
            host.finish({ completed: false });
          }
        },
        appVersion: 'rahyaab-mobile',
      });
    };

    void open().catch((cause: unknown) => {
      if (active) setLoadError(`Valley Explorer could not open: ${String(cause)}`);
    });
    return () => {
      active = false;
    };
  }, [consentState, context.practice, host, studentId]);

  if (error) {
    return (
      <View style={styles.message}>
        <Text style={styles.error}>{error}</Text>
      </View>
    );
  }
  if (!adapter) {
    return (
      <View style={styles.message}>
        <ActivityIndicator size="large" color="#315e50" />
      </View>
    );
  }
  return <ValleyExplorerGame adapter={adapter} />;
}

export const valleyExplorer: GameModule = {
  id: 'valley-explorer',
  version: '1.0.0',
  kind: 'activity',
  measures: ['interests'],
  title: 'Valley Explorer',
  contract: CONTRACT_VERSION,
  fullScreen: true,
  Screen: ValleyExplorerModule,
};

const styles = StyleSheet.create({
  message: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24 },
  error: { color: '#7c3029', fontSize: 18, textAlign: 'center' },
});
