import React, { useEffect, useState } from 'react';
import { ActivityIndicator, AppState, Animated, Platform, StyleSheet, Text, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { useFonts } from 'expo-font';
import { useKeepAwake } from 'expo-keep-awake';
import { NavigationBar, setVisibilityAsync } from 'expo-navigation-bar';
import * as ScreenOrientation from 'expo-screen-orientation';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { AppProvider, useApp } from '@/integrated-games/apna-mela/src/app/AppContext';
import type { KV } from '@/integrated-games/apna-mela/src/logic/storage';
import { LayoutProvider, useL } from '@/integrated-games/apna-mela/src/ui/layout';
import { Img, useAppear } from '@/integrated-games/apna-mela/src/ui/kit';
import { FxLayer, ToastLayer } from '@/integrated-games/apna-mela/src/ui/overlayLayers';
import { CREAM } from '@/integrated-games/apna-mela/src/ui/theme';
import { Avatar, BeforeStart, MainMenu } from '@/integrated-games/apna-mela/src/screens/Menu';
import { DayIntro, Dialogue, Story } from '@/integrated-games/apna-mela/src/screens/Story';
import {
  Diary,
  HowCard,
  LovedIt,
  MapScreen,
  StallScreen,
  Summary,
  WhatCard,
} from '@/integrated-games/apna-mela/src/screens/Gameplay';
import { Ending, Results, Reveal } from '@/integrated-games/apna-mela/src/screens/Results';
import { OverlayView } from '@/integrated-games/apna-mela/src/screens/Overlays';
import type { RiasecRecord } from '@/integrated-games/apna-mela/src/logic/session';

const FONT_FILES = {
  'Baloo2-Bold': require('../../integrated-games/apna-mela/assets/game/fonts/Baloo2-Bold.ttf'),
  'Baloo2-ExtraBold': require('../../integrated-games/apna-mela/assets/game/fonts/Baloo2-ExtraBold.ttf'),
  'Nunito-Regular': require('../../integrated-games/apna-mela/assets/game/fonts/Nunito-Regular.ttf'),
  'Nunito-SemiBold': require('../../integrated-games/apna-mela/assets/game/fonts/Nunito-SemiBold.ttf'),
  'Nunito-Bold': require('../../integrated-games/apna-mela/assets/game/fonts/Nunito-Bold.ttf'),
  'Nunito-ExtraBold': require('../../integrated-games/apna-mela/assets/game/fonts/Nunito-ExtraBold.ttf'),
};

export function ApnaMelaApp({
  storage,
  onComplete,
}: {
  storage: KV;
  onComplete: (record: RiasecRecord) => void;
}) {
  const [fontsLoaded, fontError] = useFonts(FONT_FILES);

  useEffect(() => {
    let active = true;
    let previous = ScreenOrientation.OrientationLock.DEFAULT;
    void ScreenOrientation.getOrientationLockAsync()
      .then((lock) => {
        if (active) previous = lock;
      })
      .catch((error: unknown) => {
        if (__DEV__) console.warn('Could not read the previous screen orientation', error);
      });
    void ScreenOrientation.lockAsync(ScreenOrientation.OrientationLock.LANDSCAPE)
      .catch((error: unknown) => {
        if (__DEV__) console.warn('Could not lock Apna Mela to landscape', error);
      });
    void setVisibilityAsync('hidden')
      .catch((error: unknown) => {
        if (__DEV__) console.warn('Could not hide the navigation bar for Apna Mela', error);
      });
    return () => {
      active = false;
      void ScreenOrientation.lockAsync(previous)
        .catch((error: unknown) => {
          if (__DEV__) console.warn('Could not restore the previous screen orientation', error);
        });
      void setVisibilityAsync('visible')
        .catch((error: unknown) => {
          if (__DEV__) console.warn('Could not restore the navigation bar', error);
        });
    };
  }, []);

  if (!fontsLoaded && !fontError) {
    return (
      <View style={styles.loading}>
        <ActivityIndicator size="large" color="#315e50" />
      </View>
    );
  }
  return (
    <SafeAreaProvider>
      <LayoutProvider>
        <AppProvider storage={storage} onComplete={onComplete}>
          <ApnaMelaRoot />
        </AppProvider>
      </LayoutProvider>
    </SafeAreaProvider>
  );
}

function ApnaMelaRoot() {
  const app = useApp();
  const [initError, setInitError] = useState<string | null>(null);
  useKeepAwake();

  useEffect(() => {
    let active = true;
    void app.init().catch((error: unknown) => {
      if (active) setInitError(String(error));
    });
    return () => {
      active = false;
    };
  }, [app]);

  useEffect(() => {
    const sub = AppState.addEventListener('change', (state) => {
      app.audio.suspend(state !== 'active');
      if (state === 'active' && Platform.OS === 'android') {
        void setVisibilityAsync('hidden')
          .catch((error: unknown) => {
            if (__DEV__) console.warn('Could not hide the navigation bar for Apna Mela', error);
          });
      }
    });
    return () => sub.remove();
  }, [app.audio]);

  if (initError) {
    return (
      <View style={styles.loading}>
        <Text style={styles.error}>Apna Mela could not load its saved game: {initError}</Text>
      </View>
    );
  }
  if (!app.ready) {
    return <View style={[styles.loading, { backgroundColor: CREAM }]} />;
  }
  return (
    <View style={styles.root}>
      <StatusBar hidden />
      {Platform.OS === 'android' ? <NavigationBar hidden /> : null}
      <ScreenHost />
      {app.overlays.map((overlay) => (
        <View key={overlay.key} style={StyleSheet.absoluteFill}>
          <OverlayView o={overlay} />
        </View>
      ))}
      <FxLayer />
      <ToastLayer />
      <RotateHint />
    </View>
  );
}

function ScreenHost() {
  const appear = useAppear(0, 0);
  return (
    <Animated.View style={[StyleSheet.absoluteFill, { opacity: appear }]}>
      <CurrentScreen />
    </Animated.View>
  );
}

function CurrentScreen() {
  const { screen } = useApp();
  switch (screen.name) {
    case 'menu':
      return <MainMenu />;
    case 'beforeStart':
      return <BeforeStart />;
    case 'avatar':
      return <Avatar consent={screen.consent} />;
    case 'story':
      return <Story />;
    case 'dayIntro':
      return <DayIntro />;
    case 'dialogue':
      return (
        <Dialogue
          lines={screen.lines}
          bg={screen.bg}
          onDone={screen.onDone}
          music={screen.music}
          crowd={screen.crowd}
          gameplay={screen.gameplay}
        />
      );
    case 'map':
      return <MapScreen />;
    case 'stall':
      return <StallScreen />;
    case 'what':
      return <WhatCard id={screen.id} />;
    case 'loved':
      return <LovedIt id={screen.id} />;
    case 'how':
      return <HowCard id={screen.id} />;
    case 'diary':
      return <Diary />;
    case 'summary':
      return <Summary />;
    case 'reveal':
      return <Reveal />;
    case 'results':
      return <Results first={screen.first} />;
    case 'ending':
      return <Ending />;
    default:
      return null;
  }
}

function RotateHint() {
  const layout = useL();
  if (!layout.portrait) return null;
  return (
    <View style={[StyleSheet.absoluteFill, styles.rotateHint]}>
      <Img src="characters/portrait_hudhud_happy" style={{ width: 300 * layout.s, height: 300 * layout.s }} />
      <Text style={styles.rotateTitle}>Turn your phone sideways</Text>
      <Text style={styles.rotateBody}>Apna Mela is played in landscape.</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#2C2260' },
  loading: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24 },
  error: { color: '#7c3029', fontSize: 18, textAlign: 'center' },
  rotateHint: { backgroundColor: CREAM, alignItems: 'center', justifyContent: 'center', padding: 40 },
  rotateTitle: { fontSize: 36, fontWeight: '700', textAlign: 'center' },
  rotateBody: { fontSize: 22, textAlign: 'center' },
});
