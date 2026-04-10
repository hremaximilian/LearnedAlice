# LearnedAlice

An ML-powered price direction prediction module for the [OpenAlice](https://github.com/TraderAlice/OpenAlice) trading platform. It trains a classifier on historical OHLCV data using features derived from technical indicators, then predicts whether a security's price will move **UP** or **DOWN** over a configurable forward horizon.

LearnedAlice installs into the OpenAlice monorepo as a drop-in module. It reuses the indicator functions (`SMA`, `EMA`, `RSI`, `BBANDS`, `MACD`, `ATR`) already present in OpenAlice's `analysis` domain and follows the same `createXxxTools(clients)` factory pattern as `analysis.ts`. Once registered in the `ToolCenter`, the `predictPriceDirection` tool becomes available to the AI agent alongside the existing 42 tools.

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
- [License](#license)

---

## Features

- **Five classifier backends** — Logistic Regression, Random Forest, SVM (RBF kernel), K-Nearest Neighbours, and Gradient Boosted Trees. All implemented from scratch with **zero external ML dependencies**.
- **Technical indicator features** — SMA, EMA, RSI, Bollinger Bands, MACD, ATR, volume metrics, and price return features. Reuses the indicator functions from OpenAlice's `analysis` domain (`src/domain/analysis/indicator/functions/`).
- **Hyperparameter optimisation** — Random search with k-fold cross-validation. Per-classifier search spaces, configurable trial budget.
- **Comprehensive evaluation** — Accuracy, precision, recall, F1, confusion matrix on a held-out test set. Permutation-based feature importance for all models.
- **Verified integration** — Tested against OpenAlice v0.9.0-beta.10. Adds the `predictPriceDirection` tool to the `ToolCenter` (tool count increases from 42 to 43). Build produces no errors; server starts normally on ports 3001 (MCP), 3002 (Web UI).

---

## Project Structure

```
src/
├── domain/
│   └── prediction/
│       ├── types.ts              # Shared types (ClassifierType, TrainedModel, PredictionResult, ...)
│       ├── feature-engineer.ts   # OHLCV -> normalised feature vectors using technical indicators
│       ├── model.ts              # 5 classifier backends + unified train/predict API
│       ├── tuner.ts              # Random search hyperparameter optimisation with k-fold CV
│       ├── pipeline.ts           # Orchestrator: fetch -> features -> train/tune -> predict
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
                   │  Zod inputSchema -> execute()               │
                   └──────────────────┬──────────────────────────┘
                                      │
                                      ▼
                   ┌─────────────────────────────────────────────┐
                   │           pipeline.ts (Orchestrator)        │
                   │                                             │
                   │  1. Fetch OHLCV via IndicatorContext        │
                   │  2. buildDataset() -> FeatureRow[]           │
                   │  3. autoTune?                               │
                   │     +-- YES -> tuner.tuneModel()            │
                   │     │         (random search + k-fold CV)   │
                   │     +-- NO  -> model.trainModel()           │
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

All classifiers output a probability in `(0, 1)` via the unified `predictProbability(model, features)` function. Values >= 0.5 predict UP; values < 0.5 predict DOWN.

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
| `rsi14` | 14-period RSI | Mapped from [0,100] to [-1,1] |
| `rsi7` | 7-period RSI | Mapped from [0,100] to [-1,1] |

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
| `logistic-regression` | `learningRate` (5 values), `lambdaL2` (5), `maxEpochs` (4), `patience` (4) -> 400 combinations |
| `random-forest` | `numTrees` (5), `maxDepth` (5), `minSamples` (4), `featureFraction` (5) -> 500 combinations |
| `svm` | `c` (5), `gamma` (6), `tol` (3), `maxPasses` (3) -> 270 combinations |
| `knn` | `k` (7), `distanceWeighted` (2) -> 14 combinations |
| `gradient-boosted-trees` | `numTrees` (5), `maxDepth` (5), `minSamples` (4), `learningRate` (5) -> 500 combinations |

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

### Prerequisites

- OpenAlice v0.9.0-beta.10 (or compatible)
- Node.js 22+
- pnpm 10+

### Installation Steps

**1. Copy the domain layer** into OpenAlice's source tree:

```bash
# From the OpenAlice repository root
mkdir -p src/domain/prediction
cp <learned-alice>/src/domain/prediction/*.ts src/domain/prediction/
```

This places 6 files alongside the existing domains (`analysis`, `trading`, `brain`, ...):

```
src/domain/prediction/
  types.ts              # ClassifierType, TrainedModel, PredictionResult, ...
  feature-engineer.ts   # Imports SMA/EMA/RSI/BBANDS/MACD/ATR from ../analysis/indicator/functions/
  model.ts              # 5 classifier backends, zero external deps
  tuner.ts              # Random search + k-fold CV hyperparameter optimisation
  pipeline.ts           # Orchestrator: fetch -> features -> train/tune -> predict
  index.ts              # Barrel export
```

All relative imports (`../analysis/indicator/types`, `../analysis/indicator/functions/statistics`, etc.) resolve against OpenAlice's existing directory structure without modification.

**2. Copy the tool layer:**

```bash
cp <learned-alice>/src/tool/predict.ts src/tool/predict.ts
```

The tool file uses the `@/` path alias (configured in OpenAlice's `tsconfig.json`) to import types:

```typescript
import type { EquityClientLike, CryptoClientLike, ... } from '@/domain/market-data/client/types'
import type { IndicatorContext, OhlcvData } from '@/domain/analysis/indicator/types'
```

**3. Register in `src/main.ts`:**

Add the import alongside the other tool imports (near line 29):

```typescript
import { createAnalysisTools } from './tool/analysis.js'
import { createPredictTools } from './tool/predict.js'   // <-- add this line
```

Register the tool in the tool registration block (near line 218):

```typescript
toolCenter.register(createAnalysisTools(equityClient, cryptoClient, currencyClient, commodityClient), 'analysis')
toolCenter.register(createPredictTools(equityClient, cryptoClient, currencyClient, commodityClient), 'prediction')  // <-- add this line
```

**4. Build and verify:**

```bash
pnpm build && pnpm dev
```

Expected startup log:

```
tool-center: 43 tools registered     # was 42 before LearnedAlice
plugin started: mcp
web plugin listening on http://localhost:3002
```

### Dependency Injection

`createPredictTools` accepts the same four data clients as `createAnalysisTools`, which are already instantiated in `main.ts`:

```typescript
export function createPredictTools(
  equityClient: EquityClientLike,
  cryptoClient: CryptoClientLike,
  currencyClient: CurrencyClientLike,
  commodityClient: CommodityClientLike,
)
```

Internally, it builds an `IndicatorContext` (the same abstraction used by `analysis.ts`) that routes data fetching to the correct client based on the `asset` parameter. No additional configuration or API keys are required beyond what OpenAlice already provides.

---

## API Reference

### Domain Layer

#### `buildDataset(data, lookbackBars, forwardBars)` -> `Dataset`

Slides a window across OHLCV data, computes features, and labels each row.

#### `computeWindowFeatures(windowData, fullData, windowEnd)` -> `Record<string, number>`

Computes features for a single lookback window. Used both during dataset construction and for predicting on the latest bar.

#### `trainModel(dataset, modelType, options?)` -> `TrainedModel`

Trains a classifier. Dispatches to the appropriate backend based on `modelType`.

#### `predictProbability(model, featureVector)` -> `number`

Predicts the probability of price going UP (0 to 1). Dispatches inference based on `model.modelType`.

#### `tuneModel(dataset, modelType, options?)` -> `TuningResult`

Performs hyperparameter tuning via random search + k-fold CV. Returns the best model retrained on the full dataset.

#### `runPredictionPipeline(request, context)` -> `Promise<PredictionResult>`

End-to-end orchestrator. Fetches data, engineers features, trains (or tunes + trains), predicts, and assembles the result.

### Tool Layer

#### `createPredictTools(...clients)` -> `Record<string, Tool>`

Returns a `predictPriceDirection` tool for the Vercel AI SDK.

---

## Tool Input Schema

| Parameter | Type | Default | Description |
|---|---|---|---|
| `asset` | `'equity' \| 'crypto' \| 'currency' \| 'commodity'` | required | Asset class -- determines which data source to use |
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

## Copyright & License

Copyright (C) 2026 Thomas Liu

LearnedAlice is free software: you can redistribute it and/or modify it under the terms of the **GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version**.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the [LICENSE](./LICENSE) file for the full license text, or visit [GNU AGPL v3](https://www.gnu.org/licenses/agpl-3.0.en.html).
