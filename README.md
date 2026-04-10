# ML Price Direction Predictor

A machine-learning prediction tool for the [OpenAlice](https://github.com/TraderAlice/OpenAlice) trading platform. It trains a classifier on historical OHLCV data using features derived from technical indicators, then predicts whether a security's price will move **UP** or **DOWN** over a configurable forward horizon.

The tool is designed as a drop-in module that follows the same factory pattern as the existing `analysis.ts` tool in OpenAlice and integrates with the Vercel AI SDK `ToolCenter`.

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Supported Classifiers](#supported-classifiers)
- [Feature Engineering](#feature-engineering)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Integration with OpenAlice](#integration-with-openalice)
- [API Reference](#api-reference)
- [Tool Input Schema](#tool-input-schema)
- [Tool Output](#tool-output)
- [Usage Examples](#usage-examples)
- [Design Decisions](#design-decisions)
- [License](#license)

---

## Features

- **Five classifier backends** — Logistic Regression, Random Forest, SVM (RBF kernel), K-Nearest Neighbours, and Gradient Boosted Trees. All implemented from scratch with **zero external ML dependencies**.
- **Technical indicator features** — SMA, EMA, RSI, Bollinger Bands, MACD, ATR, volume metrics, and price return features. Reuses the indicator functions from OpenAlice's `analysis` domain.
- **Hyperparameter optimisation** — Random search with k-fold cross-validation. Per-classifier search spaces, configurable trial budget.
- **Comprehensive evaluation** — Accuracy, precision, recall, F1, confusion matrix on a held-out test set. Permutation-based feature importance for all models.
- **OpenAlice-compatible** — Same `createXxxTools(clients)` factory pattern, Vercel AI SDK `tool()` wrapper with Zod schemas, `IndicatorContext` data access. Register in `ToolCenter` alongside the existing tools.

---

## Project Structure

```
src/
├── domain/
│   └── prediction/
│       ├── types.ts              # Shared types (ClassifierType, TrainedModel, PredictionResult, ...)
│       ├── feature-engineer.ts   # OHLCV → normalised feature vectors using technical indicators
│       ├── model.ts              # 5 classifier backends + unified train/predict API
│       ├── tuner.ts              # Random search hyperparameter optimisation with k-fold CV
│       ├── pipeline.ts           # Orchestrator: fetch → features → train/tune → predict
│       └── index.ts              # Barrel export
└── tool/
    └── predict.ts                # Vercel AI SDK tool layer (Zod schema + factory function)
```

---

## Architecture

```
                   ┌─────────────────────────────────────────────┐
                   │           predict.ts (Tool Layer)           │
                   │  createPredictTools(equity, crypto, ...)   │
                   │  Zod inputSchema → execute()                │
                   └──────────────────┬──────────────────────────┘
                                      │
                                      ▼
                   ┌─────────────────────────────────────────────┐
                   │           pipeline.ts (Orchestrator)        │
                   │                                             │
                   │  1. Fetch OHLCV via IndicatorContext        │
                   │  2. buildDataset() → FeatureRow[]           │
                   │  3. autoTune?                               │
                   │     ├─ YES → tuner.tuneModel()              │
                   │     │         (random search + k-fold CV)   │
                   │     └─ NO  → model.trainModel()             │
                   │  4. model.predictProbability()              │
                   │  5. Return PredictionResult                 │
                   └──────┬─────────────────────┬────────────────┘
                          │                     │
              ┌───────────▼──────────┐  ┌───────▼───────────────┐
              │   feature-engineer   │  │       model.ts        │
              │                      │  │                       │
              │ computeWindowFeatures│  │ trainModel()          │
              │ buildDataset()       │  │ predictProbability()  │
              │                      │  │                       │
              │ Indicators used:     │  │ Backends:             │
              │  SMA, EMA, RSI,      │  │  Logistic Regression  │
              │  BBANDS, MACD, ATR,  │  │  Random Forest        │
              │  Volume, Returns     │  │  SVM (RBF, SMO)      │
              └──────────────────────┘  │  KNN (dist-weighted)  │
                                        │  Gradient Boosted     │
                                        └───────────────────────┘
```

---

## Supported Classifiers

| `modelType` | Algorithm | Key Characteristics | Default Hyperparameters |
|---|---|---|---|
| `logistic-regression` | L2-regularised, gradient descent with early stopping | Fast, interpretable baseline. Feature importance = `|weights|`. | lr=0.01, L2=0.001, 300 epochs, patience=20 |
| `random-forest` | Bagged CART with random feature subsets | Handles non-linear patterns. Majority vote. Permutation importance. | 50 trees, max_depth=8, min_samples=5, feature_frac=0.7 |
| `svm` | RBF-kernel, SMO dual optimisation | Effective in high-dimensional spaces. Stores support vectors. | C=1.0, gamma=auto(1/n_features), tol=0.001, 100 passes |
| `knn` | K-Nearest Neighbours, inverse-distance weighted | Non-parametric, lazy learning. Permutation importance. | k=7, distance-weighted=true |
| `gradient-boosted-trees` | Sequential shallow regression trees on log-odds residuals | Often highest accuracy on tabular data. Permutation importance. | 80 trees, max_depth=4, min_samples=5, lr=0.1 |

All classifiers output a probability in `(0, 1)` via the unified `predictProbability(model, features)` function. Values ≥ 0.5 predict UP; values < 0.5 predict DOWN.

---

## Feature Engineering

The feature engineering module (`feature-engineer.ts`) computes approximately **20 normalised features** for each lookback window of OHLCV bars:

### Price Return Features
| Feature | Description | Normalisation |
|---|---|---|
| `return_1bar` | Close vs previous close | Clamped percentage change to [-1, 1] |
| `return_5bar` | Close vs 5 bars ago | Clamped percentage change to [-1, 1] |
| `return_window` | Close vs first bar in window | Clamped percentage change to [-1, 1] |

### Moving Average Ratios
| Feature | Description | Normalisation |
|---|---|---|
| `price_to_sma10` | Current price vs 10-period SMA | `(close - SMA) / SMA` |
| `sma10_slope` | Rate of change of SMA(10) | Percentage change |
| `price_to_sma20` | Current price vs 20-period SMA | `(close - SMA) / SMA` |
| `price_to_sma50` | Current price vs 50-period SMA | `(close - SMA) / SMA` |
| `price_to_ema12` | Current price vs 12-period EMA | `(close - EMA) / EMA` |
| `price_to_ema26` | Current price vs 26-period EMA | `(close - EMA) / EMA` |

### Oscillator / Momentum Features
| Feature | Description | Normalisation |
|---|---|---|
| `rsi14` | 14-period RSI | Mapped from [0,100] → [-1,1] |
| `rsi7` | 7-period RSI | Mapped from [0,100] → [-1,1] |

### Volatility / Band Features
| Feature | Description | Normalisation |
|---|---|---|
| `bb_position` | Position within Bollinger Bands (20,2) | Centred: `(pos - 0.5)` in [-0.5, 0.5] |
| `bb_width` | Band width relative to middle | `range / middle` |
| `macd_histogram` | MACD histogram value | Divided by close STDEV |
| `macd_signal_diff` | MACD line minus signal line | Divided by close STDEV |
| `atr14_normalised` | 14-period Average True Range | `ATR / close` |

### Volume Features
| Feature | Description | Normalisation |
|---|---|---|
| `volume_ratio` | Last bar volume vs window average | `(vol / avg) - 1` |
| `volume_trend` | Recent 5-bar vs older 5-bar volume | `(recent / older) - 1` |

### Candlestick Shape
| Feature | Description | Normalisation |
|---|---|---|
| `hl_spread` | High-Low range | `(H - L) / close` |
| `oc_body` | Open-Close body | `(C - O) / close` |

### Labelling

For each window, the label is:
- **+1 (UP)** if `close[t + forwardBars] > close[t]`
- **-1 (DOWN)** otherwise

---

## Hyperparameter Tuning

When `autoTune: true` is set, the pipeline invokes `tuneModel()` from `tuner.ts`, which performs **random search** over a per-classifier search space, evaluated via **k-fold cross-validation**.

### Per-Classifier Search Spaces

| Classifier | Hyperparameters Tuned |
|---|---|
| `logistic-regression` | `learningRate` (5 values), `lambdaL2` (5), `maxEpochs` (4), `patience` (4) → 400 combinations |
| `random-forest` | `numTrees` (5), `maxDepth` (5), `minSamples` (4), `featureFraction` (5) → 500 combinations |
| `svm` | `c` (5), `gamma` (6), `tol` (3), `maxPasses` (3) → 270 combinations |
| `knn` | `k` (7), `distanceWeighted` (2) → 14 combinations |
| `gradient-boosted-trees` | `numTrees` (5), `maxDepth` (5), `minSamples` (4), `learningRate` (5) → 500 combinations |

### Default Tuning Budget

| Parameter | Default | Description |
|---|---|---|
| `maxTrials` | 12 | Number of random configurations to evaluate |
| `cvFolds` | 5 | Number of folds for cross-validation |
| `optimiseMetric` | `f1` | Metric used to rank configurations |

### How It Works

1. Sample N random configurations from the classifier's search space.
2. For each configuration:
   - Split data into k folds (shuffled).
   - Train on k-1 folds, evaluate F1 on the held-out fold.
   - Record mean F1 across folds.
3. Select the configuration with the highest mean CV F1.
4. **Retrain on the full dataset** with the best configuration.
5. Return the model with a tuning report (best params, CV score, top trial history).

---

## Integration with OpenAlice

### Registering the Tool

During bootstrap, add alongside the existing tools:

```typescript
import { createPredictTools } from '@/tool/predict.js'

toolCenter.register(
  createPredictTools(equityClient, cryptoClient, currencyClient, commodityClient),
  'prediction',
)
```

### Dependency Injection

`createPredictTools` accepts the same four data clients as `createAnalysisTools`:

```typescript
export function createPredictTools(
  equityClient: EquityClientLike,
  cryptoClient: CryptoClientLike,
  currencyClient: CurrencyClientLike,
  commodityClient: CommodityClientLike,
)
```

Internally, it builds an `IndicatorContext` (the same abstraction used by `analysis.ts`) that routes data fetching to the correct client based on the `asset` parameter.

---

## API Reference

### Domain Layer

#### `buildDataset(data, lookbackBars, forwardBars)` → `Dataset`

Slides a window across OHLCV data, computes features, and labels each row.

#### `computeWindowFeatures(windowData, fullData, windowEnd)` → `Record<string, number>`

Computes features for a single lookback window. Used both during dataset construction and for predicting on the latest bar.

#### `trainModel(dataset, modelType, options?)` → `TrainedModel`

Trains a classifier. Dispatches to the appropriate backend based on `modelType`.

#### `predictProbability(model, featureVector)` → `number`

Predicts the probability of price going UP (0 to 1). Dispatches inference based on `model.modelType`.

#### `tuneModel(dataset, modelType, options?)` → `TuningResult`

Performs hyperparameter tuning via random search + k-fold CV. Returns the best model retrained on the full dataset.

#### `runPredictionPipeline(request, context)` → `Promise<PredictionResult>`

End-to-end orchestrator. Fetches data, engineers features, trains (or tunes + trains), predicts, and assembles the result.

### Tool Layer

#### `createPredictTools(...clients)` → `Record<string, Tool>`

Returns a `predictPriceDirection` tool for the Vercel AI SDK.

---

## Tool Input Schema

| Parameter | Type | Default | Description |
|---|---|---|---|
| `asset` | `'equity' \| 'crypto' \| 'currency' \| 'commodity'` | required | Asset class — determines which data source to use |
| `symbol` | `string` | required | Ticker symbol, e.g. `"AAPL"`, `"BTCUSD"`, `"EURUSD"` |
| `interval` | `string` | required | K-line interval, e.g. `"1d"`, `"1h"`, `"1w"` |
| `lookbackBars` | `integer [20..200]` | `50` | Number of historical bars per feature window |
| `forwardBars` | `integer [1..20]` | `1` | Bars ahead to define the prediction target |
| `modelType` | `ClassifierType` | `"logistic-regression"` | Which classifier algorithm to train |
| `autoTune` | `boolean` | `false` | Enable hyperparameter optimisation via random search + k-fold CV |

---

## Tool Output

```typescript
{
  // Human-readable one-liner
  summary: "AAPL is predicted to go UP (model: random-forest, confidence: 72.3%, raw probability: 86.1%, tuned (CV F1: 58.2%, 12 trials))",

  prediction: {
    symbol: "AAPL",
    modelType: "random-forest",
    direction: "UP",           // "UP" or "DOWN"
    confidence: 0.723,         // [0, 1] distance from decision boundary
    rawProbability: 0.861,     // sigmoid output before thresholding
  },

  modelEvaluation: {
    classifier: "random-forest",
    accuracy: 56.78,           // percentage
    precision: 58.12,
    recall: 61.34,
    f1Score: 59.67,
    confusionMatrix: { truePositive, falsePositive, trueNegative, falseNegative },
  },

  // Top 5 indicators that influenced this specific prediction
  topFeatureContributions: [
    { indicator: "rsi14",     value: -0.3421, importance: 0.1234, contribution: -0.0422 },
    { indicator: "bb_position", value: 0.2156, importance: 0.0987, contribution: 0.0213 },
    ...
  ],

  // Model-level feature importance ranking (top 10)
  featureImportance: [
    { indicator: "macd_histogram", importance: 15.23 },
    { indicator: "rsi14",          importance: 12.87 },
    ...
  ],

  // Present when autoTune was enabled
  tuningReport: {
    tuned: true,
    bestParams: { numTrees: 80, maxDepth: 8, minSamples: 5, featureFraction: 0.7 },
    cvScore: 58.2,               // mean F1 across CV folds (percentage)
    trialsEvaluated: 12,
    topTrials: [
      { params: { ... }, score: 0.582 },
      { params: { ... }, score: 0.561 },
      ...
    ],
  },

  metadata: {
    dataPoints: 342,
    trainedAt: "2026-04-10T10:30:00.000Z",
  },
}
```

---

## Usage Examples

### Basic prediction with default logistic regression

```typescript
const result = await predictPriceDirection({
  asset: 'equity',
  symbol: 'AAPL',
  interval: '1d',
})
```

### Random Forest with auto-tuning

```typescript
const result = await predictPriceDirection({
  asset: 'equity',
  symbol: 'AAPL',
  interval: '1d',
  modelType: 'random-forest',
  lookbackBars: 60,
  forwardBars: 5,
  autoTune: true,
})
```

### Gradient Boosted Trees for crypto

```typescript
const result = await predictPriceDirection({
  asset: 'crypto',
  symbol: 'BTCUSD',
  interval: '1h',
  modelType: 'gradient-boosted-trees',
  forwardBars: 3,
  autoTune: true,
})
```

### SVM for forex

```typescript
const result = await predictPriceDirection({
  asset: 'currency',
  symbol: 'EURUSD',
  interval: '1d',
  modelType: 'svm',
  lookbackBars: 80,
})
```

### KNN for commodities

```typescript
const result = await predictPriceDirection({
  asset: 'commodity',
  symbol: 'GOLD',
  interval: '1w',
  modelType: 'knn',
  forwardBars: 2,
})
```

---

## Design Decisions

### Why zero external ML dependencies?

The tool is designed to be self-contained within the OpenAlice monorepo. All five classifiers are implemented from scratch in TypeScript. This ensures:
- No native binary dependencies (portable across platforms).
- No version conflict issues with the existing `package.json`.
- Full control over serialisation and inference behaviour.
- Easy to audit and understand.

### Why random search instead of grid search?

Random search is more sample-efficient than grid search when only a few hyperparameters significantly affect performance (Bergstra & Bengio, 2012). With 12 trials and 5-fold CV, the tuner evaluates 60 train/test cycles — a practical budget for real-time tool invocation.

### Why permutation importance for tree models?

Permutation feature importance is model-agnostic and works correctly for any classifier, unlike Gini importance which is biased toward high-cardinality features. The implementation shuffles each feature column on the held-out test set and measures the accuracy drop.

### Why normalise features to roughly [-1, 1]?

Gradient descent converges faster when features are on similar scales. The logistic regression and SVM backends benefit directly. Tree-based models are scale-invariant but consistent normalisation makes feature importance scores more comparable.

### Why logistic regression as default?

It is the fastest to train, produces interpretable weights, and serves as a strong baseline. The AI agent can upgrade to more complex models when the situation warrants it.

---

## License

This module is part of the OpenAlice project. See the upstream repository for license information.
