// Copyright (C) 2026 Thomas Liu
// SPDX-License-Identifier: AGPL-3.0-or-later

/**
 * Prediction Types — type definitions for the ML-based price prediction subsystem.
 *
 * Supports multiple classifier backends: logistic regression, random forest,
 * SVM, KNN, and gradient-boosted trees.  The `TrainedModel` type uses a
 * `modelType` discriminator so consumers can identify which algorithm produced
 * the model and interpret the model-specific payload accordingly.
 */

// ---------------------------------------------------------------------------
// Supported classifiers
// ---------------------------------------------------------------------------

/** All classifier algorithms available for price-direction prediction */
export type ClassifierType =
  | 'logistic-regression'
  | 'random-forest'
  | 'svm'
  | 'knn'
  | 'gradient-boosted-trees'

export const CLASSIFIER_TYPES: ClassifierType[] = [
  'logistic-regression',
  'random-forest',
  'svm',
  'knn',
  'gradient-boosted-trees',
]

export const CLASSIFIER_DESCRIPTIONS: Record<ClassifierType, string> = {
  'logistic-regression':
    'Linear classifier with L2 regularisation trained via gradient descent. Fast, interpretable, strong baseline.',
  'random-forest':
    'Ensemble of decision trees with bagging and random feature subsets. Handles non-linear relationships well.',
  'svm':
    'Support Vector Machine with RBF kernel. Effective in high-dimensional spaces, maximises margin.',
  'knn':
    'K-Nearest Neighbours classifier. Instance-based, non-parametric. Predicts by majority vote of k closest samples.',
  'gradient-boosted-trees':
    'Sequential ensemble of shallow decision trees trained with gradient boosting. Often highest accuracy on tabular data.',
}

// ---------------------------------------------------------------------------
// Core data types
// ---------------------------------------------------------------------------

/** Input parameters required to run a prediction */
export interface PredictionRequest {
  /** Ticker symbol, e.g. "AAPL", "BTCUSD" */
  symbol: string
  /** Asset class — determines which data client to use */
  asset: 'equity' | 'crypto' | 'currency' | 'commodity'
  /** K-line interval, e.g. "1d", "1h", "1w" */
  interval: string
  /** Number of historical bars used as the lookback window for feature construction */
  lookbackBars: number
  /** Number of bars into the future to define the prediction target (default: 1) */
  forwardBars: number
  /** Which classifier algorithm to train. Default: 'logistic-regression' */
  modelType: ClassifierType
  /** Whether to perform hyperparameter tuning via random search + k-fold CV before training. Default: false */
  autoTune: boolean
}

/** A single engineered feature row computed from OHLCV data + technical indicators */
export interface FeatureRow {
  /** Normalised feature values, keyed by feature name */
  features: Record<string, number>
  /** Ground-truth label: +1 if price went UP, -1 if price went DOWN */
  label: 1 | -1
  /** The date (ISO string) of the last bar in the lookback window */
  date: string
}

/** Dataset ready for model training / evaluation */
export interface Dataset {
  rows: FeatureRow[]
  featureNames: string[]
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/** Confusion matrix for binary classification */
export interface ConfusionMatrix {
  truePositive: number
  falsePositive: number
  trueNegative: number
  falseNegative: number
}

/** Metrics computed on held-out test data */
export interface EvaluationMetrics {
  accuracy: number
  precision: number
  recall: number
  f1: number
  confusionMatrix: ConfusionMatrix
}

// ---------------------------------------------------------------------------
// Trained model — polymorphic with modelType discriminator
// ---------------------------------------------------------------------------

/**
 * Serialisable trained model payload.
 *
 * The `modelType` field identifies which algorithm was used.  Some fields are
 * only populated for certain model types:
 *
 *   - weights / bias           → logistic-regression, svm
 *   - trees                    → random-forest, gradient-boosted-trees
 *   - trainVectors / trainLabels → knn
 *   - featureImportance        → all models (populated where computable)
 */
export interface TrainedModel {
  /** Which algorithm produced this model */
  modelType: ClassifierType
  /** Feature names in the order they were trained */
  featureNames: string[]

  // --- Linear model weights (logistic-regression, svm) ---
  weights?: number[]
  bias?: number

  // --- Tree ensemble (random-forest, gradient-boosted-trees) ---
  trees?: SerializedTree[]

  // --- Instance-based (knn) ---
  trainVectors?: number[][]
  trainLabels?: number[]
  knnK?: number

  // --- Feature importance (all models, normalised to sum to 1) ---
  featureImportance?: number[]

  // --- Hyperparameter tuning ---
  /** Whether hyperparameter tuning was performed */
  tuned?: boolean
  /** Best hyperparameters found by the tuner (if tuned) */
  bestParams?: Record<string, unknown>
  /** Mean cross-validation F1 score of the best config (if tuned) */
  cvScore?: number

  // --- Training metadata ---
  epochs?: number
  finalLoss: number
  evaluation: EvaluationMetrics
  trainedAt: string
}

// ---------------------------------------------------------------------------
// Decision tree — serialisable
// ---------------------------------------------------------------------------

/** A single decision node or leaf in a tree */
export interface SerializedTreeNode {
  /** If this is a leaf node, the predicted class label (-1 or 1) */
  label?: -1 | 1
  /** If this is a leaf node, the proportion of UP samples at this leaf */
  probability?: number
  /** If this is a split node, the feature index to split on */
  featureIndex?: number
  /** If this is a split node, the threshold value */
  threshold?: number
  /** Left child (feature value <= threshold) */
  left?: SerializedTreeNode
  /** Right child (feature value > threshold) */
  right?: SerializedTreeNode
}

/** A complete decision tree */
export interface SerializedTree {
  root: SerializedTreeNode
}

// ---------------------------------------------------------------------------
// Prediction result
// ---------------------------------------------------------------------------

/** The final prediction output returned to the caller */
export interface PredictionResult {
  /** The symbol that was predicted */
  symbol: string
  /** Which classifier was used */
  modelType: ClassifierType
  /** Direction: "UP" or "DOWN" */
  direction: 'UP' | 'DOWN'
  /** Confidence score in [0, 1] — higher means more confident */
  confidence: number
  /** Model evaluation metrics so the user can gauge reliability */
  evaluation: EvaluationMetrics
  /** Feature contributions — which indicators moved the needle the most */
  featureContributions: Array<{ name: string; value: number; weight: number }>
  /** Feature importance (model-level, normalised) */
  featureImportance?: Array<{ name: string; importance: number }>
  /** Tuning report — present when autoTune was enabled */
  tuningReport?: {
    tuned: boolean
    bestParams: Record<string, unknown>
    cvScore: number
    trialsEvaluated: number
    topTrials: Array<{ params: Record<string, unknown>; score: number }>
  }
  /** Raw probability before thresholding */
  rawProbability: number
  /** Training metadata */
  trainedAt: string
  /** Number of data points used */
  dataPoints: number
}
