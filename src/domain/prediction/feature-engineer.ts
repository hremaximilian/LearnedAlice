// Copyright (C) 2026 Thomas Liu
// SPDX-License-Identifier: AGPL-3.0-or-later

/**
 * Feature Engineer — transforms raw OHLCV data into ML-ready feature vectors.
 *
 * Uses the same technical indicator functions from the analysis subsystem
 * (SMA, EMA, RSI, BBANDS, MACD, ATR) to compute normalised features for each
 * lookback window, then labels them based on future price movement.
 *
 * Design goals:
 *   - Pure functions, no side effects, easy to test.
 *   - All features are normalised to roughly [-1, 1] to aid gradient descent.
 *   - Labels: +1 if close[t+forwardBars] > close[t], else -1.
 */
import type { OhlcvData } from '../analysis/indicator/types'
import { SMA, EMA, STDEV } from '../analysis/indicator/functions/statistics'
import { RSI, BBANDS, MACD, ATR } from '../analysis/indicator/functions/technical'
import type { FeatureRow, Dataset } from './types'

// ---------------------------------------------------------------------------
// Normalisation helpers
// ---------------------------------------------------------------------------

/** Min-max normalisation into [0, 1] */
function minMax(values: number[]): number[] {
  const min = Math.min(...values)
  const max = Math.max(...values)
  const range = max - min || 1
  return values.map((v) => (v - min) / range)
}

/** Z-score normalisation (population std-dev) */
function zScore(values: number[]): number[] {
  if (values.length === 0) return []
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  const std = Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / values.length) || 1
  return values.map((v) => (v - mean) / std)
}

/** Percentage change between two values, clamped to [-1, 1] */
function pctChange(current: number, previous: number): number {
  if (previous === 0) return 0
  return Math.max(-1, Math.min(1, (current - previous) / previous))
}

// ---------------------------------------------------------------------------
// Feature computation for a single window
// ---------------------------------------------------------------------------

/**
 * Compute normalised feature values for one lookback window of OHLCV bars.
 *
 * The window is the sub-slice `data[endIndex - lookbackBars + 1 .. endIndex]`.
 * Returns a record of feature-name -> normalised-value.
 */
export function computeWindowFeatures(
  windowData: OhlcvData[],
  fullData: OhlcvData[],
  windowEnd: number,
): Record<string, number> {
  const closes = windowData.map((d) => d.close)
  const highs = windowData.map((d) => d.high)
  const lows = windowData.map((d) => d.low)
  const opens = windowData.map((d) => d.open)
  const volumes = windowData.map((d) => d.volume ?? 0)

  const features: Record<string, number> = {}

  // --- 1. Price-return features (normalised by recent std-dev) ---
  const currentClose = closes[closes.length - 1]
  const prevClose = closes.length >= 2 ? closes[closes.length - 2] : currentClose
  const firstClose = closes[0]

  features['return_1bar'] = pctChange(currentClose, prevClose)

  // 5-bar return if we have enough data
  if (closes.length >= 6) {
    features['return_5bar'] = pctChange(currentClose, closes[closes.length - 6])
  }

  // Full-window return
  features['return_window'] = pctChange(currentClose, firstClose)

  // --- 2. SMA ratios (price relative to moving average) ---
  if (closes.length >= 10) {
    const sma10 = SMA(closes, 10)
    features['price_to_sma10'] = (currentClose - sma10) / (sma10 || 1)
    features['sma10_slope'] = pctChange(sma10, SMA(closes.slice(0, -1), 10))
  }
  if (closes.length >= 20) {
    const sma20 = SMA(closes, 20)
    features['price_to_sma20'] = (currentClose - sma20) / (sma20 || 1)
  }
  if (closes.length >= 50) {
    const sma50 = SMA(closes, 50)
    features['price_to_sma50'] = (currentClose - sma50) / (sma50 || 1)
  }

  // --- 3. EMA ratio ---
  if (closes.length >= 12) {
    const ema12 = EMA(closes, 12)
    features['price_to_ema12'] = (currentClose - ema12) / (ema12 || 1)
  }
  if (closes.length >= 26) {
    const ema26 = EMA(closes, 26)
    features['price_to_ema26'] = (currentClose - ema26) / (ema26 || 1)
  }

  // --- 4. RSI (normalised to [-1, 1]) ---
  if (closes.length >= 15) {
    const rsi = RSI(closes, 14)
    features['rsi14'] = (rsi - 50) / 50 // maps [0,100] -> [-1,1]
  }
  if (closes.length >= 8) {
    const rsi7 = RSI(closes, 7)
    features['rsi7'] = (rsi7 - 50) / 50
  }

  // --- 5. Bollinger Band position ---
  if (closes.length >= 20) {
    const bb = BBANDS(closes, 20, 2)
    const bbRange = bb.upper - bb.lower || 1
    features['bb_position'] = (currentClose - bb.lower) / bbRange - 0.5 // centred around 0
    features['bb_width'] = bbRange / (bb.middle || 1)
  }

  // --- 6. MACD ---
  if (closes.length >= 35) {
    try {
      const macd = MACD(closes, 12, 26, 9)
      features['macd_histogram'] = macd.histogram / (STDEV(closes) || 1)
      features['macd_signal_diff'] = (macd.macd - macd.signal) / (STDEV(closes) || 1)
    } catch {
      // Not enough data after all — leave as zero
      features['macd_histogram'] = 0
      features['macd_signal_diff'] = 0
    }
  }

  // --- 7. ATR (volatility proxy) ---
  if (highs.length >= 15) {
    const atr = ATR(highs, lows, closes, 14)
    features['atr14_normalised'] = atr / (currentClose || 1)
  }

  // --- 8. Volume features ---
  if (volumes.some((v) => v > 0)) {
    const avgVolume = volumes.reduce((a, b) => a + b, 0) / volumes.length || 1
    features['volume_ratio'] = volumes[volumes.length - 1] / avgVolume - 1

    if (volumes.length >= 10) {
      const recentVol = volumes.slice(-5).reduce((a, b) => a + b, 0) / 5
      const olderVol = volumes.slice(-10, -5).reduce((a, b) => a + b, 0) / 5 || 1
      features['volume_trend'] = recentVol / olderVol - 1
    }
  } else {
    features['volume_ratio'] = 0
    features['volume_trend'] = 0
  }

  // --- 9. High-Low spread ---
  features['hl_spread'] = (highs[highs.length - 1] - lows[lows.length - 1]) / (currentClose || 1)

  // --- 10. Open-Close body ratio ---
  features['oc_body'] = (currentClose - opens[opens.length - 1]) / (currentClose || 1)

  return features
}

// ---------------------------------------------------------------------------
// Public API: build a complete dataset
// ---------------------------------------------------------------------------

/**
 * Build a labelled dataset from historical OHLCV data.
 *
 * Slides a window of `lookbackBars` across the data. For each position where
 * a label can be computed (i.e. there are `forwardBars` bars ahead), it:
 *   1. Extracts the window.
 *   2. Computes normalised indicator features.
 *   3. Labels +1 if the close `forwardBars` bars later is higher, else -1.
 *
 * @param data      - Sorted (ascending by date) OHLCV bars.
 * @param lookbackBars  - Window size for feature computation.
 * @param forwardBars   - How many bars ahead to look for labelling.
 * @returns A `Dataset` with feature rows and the ordered feature name list.
 */
export function buildDataset(
  data: OhlcvData[],
  lookbackBars: number,
  forwardBars: number,
): Dataset {
  if (data.length < lookbackBars + forwardBars) {
    throw new Error(
      `Not enough data: need at least ${lookbackBars + forwardBars} bars, got ${data.length}`,
    )
  }

  const rows: FeatureRow[] = []

  // Slide the window from left to right
  for (
    let windowEnd = lookbackBars - 1;
    windowEnd < data.length - forwardBars;
    windowEnd++
  ) {
    const windowStart = windowEnd - lookbackBars + 1
    const windowSlice = data.slice(windowStart, windowEnd + 1)

    // Compute features from the window
    const features = computeWindowFeatures(windowSlice, data, windowEnd)

    // Label: price went UP or DOWN after `forwardBars` bars
    const currentClose = data[windowEnd].close
    const futureClose = data[windowEnd + forwardBars].close
    const label: 1 | -1 = futureClose > currentClose ? 1 : -1

    rows.push({
      features,
      label,
      date: data[windowEnd].date,
    })
  }

  // Collect all feature names from the first row (they are consistent)
  const featureNames = rows.length > 0 ? Object.keys(rows[0].features) : []

  return { rows, featureNames }
}
