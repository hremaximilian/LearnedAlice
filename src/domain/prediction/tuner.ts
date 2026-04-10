// Copyright (C) 2026 Thomas Liu
// SPDX-License-Identifier: AGPL-3.0-or-later

/**
 * Hyperparameter Tuner — random search with k-fold cross-validation.
 *
 * For each classifier, defines a bounded search space of hyperparameters.
 * The tuner samples N random configurations from each space, evaluates each
 * one via k-fold CV on the training data, and returns the model trained with
 * the best-scoring configuration on the full dataset.
 *
 * Why random search?
 *   - More efficient than grid search for spaces where few hyperparameters
 *     matter (Bergstra & Bengio, 2012).
 *   - Naturally parallelisable (each trial is independent).
 *   - Easy to budget: just set `maxTrials`.
 *
 * Optimisation metric: F1 score on the held-out folds (robust to class
 * imbalance, unlike raw accuracy).
 */
import type { Dataset, TrainedModel, ClassifierType } from './types'
import { trainModel, predictProbability } from './model'

// ============================================================================
// Search space definitions per classifier
// ============================================================================

/** A single hyperparameter with a discrete set of candidate values */
interface ParamSpec {
  name: string
  values: unknown[]
}

/** The full search space for one classifier */
type SearchSpace = ParamSpec[]

const SEARCH_SPACES: Record<ClassifierType, SearchSpace> = {
  'logistic-regression': [
    { name: 'learningRate', values: [0.001, 0.005, 0.01, 0.05, 0.1] },
    { name: 'lambdaL2', values: [0.0001, 0.001, 0.01, 0.1, 1.0] },
    { name: 'maxEpochs', values: [100, 200, 400, 600] },
    { name: 'patience', values: [10, 15, 25, 35] },
  ],
  'random-forest': [
    { name: 'numTrees', values: [20, 30, 50, 80, 120] },
    { name: 'maxDepth', values: [4, 6, 8, 10, 14] },
    { name: 'minSamples', values: [2, 5, 8, 15] },
    { name: 'featureFraction', values: [0.5, 0.6, 0.7, 0.8, 1.0] },
  ],
  'svm': [
    { name: 'c', values: [0.1, 0.5, 1.0, 5.0, 10.0] },
    { name: 'gamma', values: [0, 0.01, 0.05, 0.1, 0.5, 1.0] },
    { name: 'tol', values: [0.0001, 0.001, 0.01] },
    { name: 'maxPasses', values: [50, 100, 200] },
  ],
  'knn': [
    { name: 'k', values: [3, 5, 7, 9, 13, 17, 21] },
    { name: 'distanceWeighted', values: [true, false] },
  ],
  'gradient-boosted-trees': [
    { name: 'numTrees', values: [30, 50, 80, 120, 180] },
    { name: 'maxDepth', values: [2, 3, 4, 5, 6] },
    { name: 'minSamples', values: [3, 5, 10, 15] },
    { name: 'learningRate', values: [0.01, 0.05, 0.1, 0.15, 0.2] },
  ],
}

// ============================================================================
// Random sampling from a search space
// ============================================================================

function sampleConfig(space: SearchSpace): Record<string, unknown> {
  const config: Record<string, unknown> = {}
  for (const param of space) {
    const idx = Math.floor(Math.random() * param.values.length)
    config[param.name] = param.values[idx]
  }
  return config
}

// ============================================================================
// K-Fold cross-validation
// ============================================================================

/**
 * Split row indices into k roughly equal folds (shuffled).
 */
function makeFolds(numRows: number, k: number): number[][] {
  const indices = Array.from({ length: numRows }, (_, i) => i)
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[indices[i], indices[j]] = [indices[j], indices[i]]
  }
  const folds: number[][] = Array.from({ length: k }, () => [])
  for (let i = 0; i < indices.length; i++) {
    folds[i % k].push(indices[i])
  }
  return folds
}

/**
 * Evaluate one hyperparameter configuration via k-fold CV.
 *
 * Returns the mean F1 score across folds.
 */
function crossValidate(
  dataset: Dataset,
  modelType: ClassifierType,
  hyperParams: Record<string, unknown>,
  k: number,
): number {
  const folds = makeFolds(dataset.rows.length, k)
  const f1Scores: number[] = []

  for (let foldIdx = 0; foldIdx < k; foldIdx++) {
    const testIdxSet = new Set(folds[foldIdx])
    const trainRows = dataset.rows.filter((_, i) => !testIdxSet.has(i))
    const testRows = dataset.rows.filter((_, i) => testIdxSet.has(i))

    if (trainRows.length < 5 || testRows.length < 2) continue

    const foldDataset: Dataset = {
      rows: trainRows,
      featureNames: dataset.featureNames,
    }

    // Train with these hyperparameters, skip internal test split
    const model = trainModel(foldDataset, modelType, {
      ...hyperParams,
      testFraction: 0,
      shuffle: false,
    })

    // Evaluate on held-out fold
    let tp = 0, fp = 0, fn = 0, tn = 0
    for (const row of testRows) {
      const prob = predictProbability(model, row.features)
      const predicted = prob >= 0.5 ? 1 : -1
      if (predicted === 1 && row.label === 1) tp++
      else if (predicted === 1 && row.label === -1) fp++
      else if (predicted === -1 && row.label === -1) tn++
      else fn++
    }
    const precision = (tp + fp) > 0 ? tp / (tp + fp) : 0
    const recall = (tp + fn) > 0 ? tp / (tp + fn) : 0
    const f1 = (precision + recall) > 0 ? (2 * precision * recall) / (precision + recall) : 0
    f1Scores.push(f1)
  }

  return f1Scores.length > 0 ? f1Scores.reduce((a, b) => a + b, 0) / f1Scores.length : 0
}

// ============================================================================
// Public API
// ============================================================================

export interface TuneOptions {
  /** Number of random hyperparameter configurations to try (default: 12) */
  maxTrials: number
  /** Number of folds for cross-validation (default: 5) */
  cvFolds: number
  /** Metric to optimise (currently only 'f1' supported) */
  optimiseMetric: 'f1'
}

const DEFAULT_TUNE_OPTIONS: TuneOptions = {
  maxTrials: 12,
  cvFolds: 5,
  optimiseMetric: 'f1',
}

/** Result of a single tuning trial */
export interface TuneTrial {
  /** The hyperparameter configuration evaluated */
  params: Record<string, unknown>
  /** Mean cross-validation score for this configuration */
  score: number
}

/** The complete output of the hyperparameter tuning process */
export interface TuningResult {
  /** The final model retrained on the full dataset with the best hyperparameters */
  model: TrainedModel
  /** The best hyperparameter configuration found */
  bestParams: Record<string, unknown>
  /** Mean CV score of the best configuration */
  bestScore: number
  /** All evaluated configurations with their CV scores */
  allTrials: TuneTrial[]
}

/**
 * Perform hyperparameter tuning via random search + k-fold CV, then retrain
 * the best configuration on the full dataset.
 *
 * @param dataset    - The full labelled dataset.
 * @param modelType  - Which classifier to tune.
 * @param options    - Tuning budget: maxTrials, cvFolds, optimiseMetric.
 * @returns A `TuningResult` with the retrained model, best params, and trial history.
 */
export function tuneModel(
  dataset: Dataset,
  modelType: ClassifierType,
  options?: Partial<TuneOptions>,
): TuningResult {
  const opts: TuneOptions = { ...DEFAULT_TUNE_OPTIONS, ...options }
  const space = SEARCH_SPACES[modelType]
  if (!space) {
    throw new Error(`No hyperparameter search space defined for ${modelType}`)
  }

  const trials: TuneTrial[] = []

  for (let trial = 0; trial < opts.maxTrials; trial++) {
    const params = sampleConfig(space)
    const score = crossValidate(dataset, modelType, params, opts.cvFolds)
    trials.push({ params, score })
  }

  // Find the best trial by score
  let bestIdx = 0
  for (let i = 1; i < trials.length; i++) {
    if (trials[i].score > trials[bestIdx].score) {
      bestIdx = i
    }
  }

  const bestTrial = trials[bestIdx]

  // Retrain on the full dataset with the best hyperparameters
  const bestModel = trainModel(dataset, modelType, {
    ...bestTrial.params,
    testFraction: 0.2,
  })

  return {
    model: bestModel,
    bestParams: bestTrial.params,
    bestScore: bestTrial.score,
    allTrials: trials,
  }
}
