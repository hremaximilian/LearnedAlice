// Copyright (C) 2026 Thomas Liu
// SPDX-License-Identifier: AGPL-3.0-or-later

/**
 * Prediction Pipeline — orchestrates feature engineering, model training, and inference.
 *
 * Accepts a `modelType` parameter to select which classifier backend to use.
 * When `autoTune` is enabled, runs hyperparameter optimisation via random
 * search + k-fold CV before producing the final model.
 */
import type { IndicatorContext, OhlcvData } from '../analysis/indicator/types'
import type { PredictionRequest, PredictionResult, TrainedModel } from './types'
import { buildDataset, computeWindowFeatures } from './feature-engineer'
import { trainModel, predictProbability } from './model'
import { tuneModel } from './tuner'

// ---------------------------------------------------------------------------
// Date helpers (mirroring analysis.ts pattern)
// ---------------------------------------------------------------------------

function getCalendarDays(interval: string): number {
  const match = interval.match(/^(\d+)([dwhm])$/)
  if (!match) return 365
  const n = parseInt(match[1])
  const unit = match[2]
  switch (unit) {
    case 'd': return n * 730
    case 'w': return n * 1825
    case 'h': return n * 90
    case 'm': return n * 30
    default: return 365
  }
}

function buildStartDate(interval: string): string {
  const calendarDays = getCalendarDays(interval)
  const startDate = new Date()
  startDate.setDate(startDate.getDate() - calendarDays)
  return startDate.toISOString().slice(0, 10)
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/**
 * Run the full prediction pipeline for a given symbol and classifier.
 *
 * @param request  - Parameters specifying what to predict and which model to use.
 * @param context  - Data-access context (injected by the tool layer).
 * @returns A `PredictionResult` with direction, confidence, evaluation, and feature analysis.
 */
export async function runPredictionPipeline(
  request: PredictionRequest,
  context: IndicatorContext,
): Promise<PredictionResult> {
  const { symbol, interval, lookbackBars, forwardBars, modelType, autoTune } = request

  // 1. Fetch historical data
  const rawData = await context.getHistoricalData(symbol, interval)

  // Filter to valid OHLCV and sort ascending by date
  const data = rawData
    .filter(
      (d): d is OhlcvData =>
        d.close != null && d.open != null && d.high != null && d.low != null,
    )
    .sort((a, b) => a.date.localeCompare(b.date))

  if (data.length < lookbackBars + forwardBars + 10) {
    throw new Error(
      `Insufficient historical data for ${symbol}: need at least ` +
      `${lookbackBars + forwardBars + 10} bars, got ${data.length}. ` +
      `Try a longer date range or a different interval.`,
    )
  }

  // 2. Build feature dataset
  const dataset = buildDataset(data, lookbackBars, forwardBars)

  if (dataset.rows.length < 20) {
    throw new Error(
      `Not enough feature rows after engineering: got ${dataset.rows.length}, need at least 20. ` +
      `Increase lookbackBars or provide more historical data.`,
    )
  }

  // 3. Train — with or without hyperparameter tuning
  let model: TrainedModel
  let tuningReport: PredictionResult['tuningReport']

  if (autoTune) {
    const tuningResult = tuneModel(dataset, modelType, {
      maxTrials: 12,
      cvFolds: 5,
    })
    model = tuningResult.model
    // Stamp tuning metadata onto the model
    model = {
      ...model,
      tuned: true,
      bestParams: tuningResult.bestParams,
      cvScore: tuningResult.bestScore,
    }

    // Sort trials by score descending, keep top 5
    const sortedTrials = [...tuningResult.allTrials].sort((a, b) => b.score - a.score)
    tuningReport = {
      tuned: true,
      bestParams: tuningResult.bestParams,
      cvScore: tuningResult.bestScore,
      trialsEvaluated: tuningResult.allTrials.length,
      topTrials: sortedTrials.slice(0, 5).map((t) => ({
        params: t.params,
        score: Math.round(t.score * 10000) / 10000,
      })),
    }
  } else {
    model = trainModel(dataset, modelType, {
      testFraction: 0.2,
    })
  }

  // 4. Predict on the most recent bar
  const latestWindow = data.slice(-lookbackBars)
  const latestFeatures = computeWindowFeatures(latestWindow, data, data.length - 1)

  // 5. Run inference
  const rawProbability = predictProbability(model, latestFeatures)
  const direction: 'UP' | 'DOWN' = rawProbability >= 0.5 ? 'UP' : 'DOWN'

  // Confidence: distance from 0.5, scaled to [0, 1]
  const confidence = Math.abs(rawProbability - 0.5) * 2

  // 6. Feature contributions (feature value * model-specific importance weight)
  const importance = model.featureImportance ?? model.weights?.map(Math.abs) ?? []
  const impSum = importance.reduce((a, b) => a + b, 0) || 1
  const normalisedImportance = importance.map((v) => v / impSum)

  const featureContributions = model.featureNames.map((name, i) => ({
    name,
    value: latestFeatures[name] ?? 0,
    weight: normalisedImportance[i] ?? 0,
  }))

  // Sort by absolute contribution descending
  featureContributions.sort((a, b) => Math.abs(b.value * b.weight) - Math.abs(a.value * a.weight))

  // 7. Feature importance (model-level)
  const featureImportance = model.featureImportance
    ? model.featureNames.map((name, i) => ({
        name,
        importance: model.featureImportance![i] ?? 0,
      })).sort((a, b) => b.importance - a.importance)
    : undefined

  return {
    symbol,
    modelType,
    direction,
    confidence: Math.round(confidence * 1000) / 1000,
    evaluation: model.evaluation,
    featureContributions: featureContributions.slice(0, 10),
    featureImportance: featureImportance?.slice(0, 10),
    tuningReport,
    rawProbability: Math.round(rawProbability * 10000) / 10000,
    trainedAt: model.trainedAt,
    dataPoints: dataset.rows.length,
  }
}
