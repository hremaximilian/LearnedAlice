// Copyright (C) 2026 Thomas Liu
// SPDX-License-Identifier: AGPL-3.0-or-later

/**
 * Predict Tool — ML-powered security price direction predictor with multiple classifiers.
 *
 * This tool follows the same factory pattern as `analysis.ts`.  It exposes
 * a `predictPriceDirection` tool that:
 *
 *   1. Fetches historical OHLCV data through the shared `IndicatorContext`.
 *   2. Engineers features from technical indicators (SMA, EMA, RSI, BBANDS,
 *      MACD, ATR, volume metrics, price returns).
 *   3. Trains the selected classifier on the labelled historical data.
 *   4. Predicts whether the security price will go UP or DOWN.
 *   5. Returns direction, confidence, evaluation metrics, feature contributions,
 *      and feature importance.
 *
 * Supported classifiers:
 *   - logistic-regression  (fast, interpretable baseline)
 *   - random-forest        (non-linear, bagged ensemble)
 *   - svm                  (RBF-kernel support vector machine)
 *   - knn                  (K-nearest neighbours, distance-weighted)
 *   - gradient-boosted-trees (sequential boosting, high accuracy on tabular data)
 *
 * Usage (by the AI agent):
 *   predictPriceDirection({
 *     asset: 'equity',
 *     symbol: 'AAPL',
 *     interval: '1d',
 *     lookbackBars: 50,
 *     forwardBars: 5,
 *     modelType: 'random-forest',
 *   })
 */
import { tool } from 'ai'
import { z } from 'zod'
import type {
  EquityClientLike,
  CryptoClientLike,
  CurrencyClientLike,
  CommodityClientLike,
} from '@/domain/market-data/client/types'
import type { IndicatorContext, OhlcvData } from '@/domain/analysis/indicator/types'
import { runPredictionPipeline } from '@/domain/prediction/pipeline'
import { CLASSIFIER_DESCRIPTIONS } from '@/domain/prediction/types'
import type { PredictionRequest, ClassifierType } from '@/domain/prediction/types'

// ---------------------------------------------------------------------------
// Date helpers (mirroring analysis.ts to keep the tool self-contained)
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
// IndicatorContext builder (same pattern as analysis.ts)
// ---------------------------------------------------------------------------

function buildContext(
  asset: 'equity' | 'crypto' | 'currency' | 'commodity',
  equityClient: EquityClientLike,
  cryptoClient: CryptoClientLike,
  currencyClient: CurrencyClientLike,
  commodityClient: CommodityClientLike,
): IndicatorContext {
  return {
    getHistoricalData: async (symbol, interval) => {
      const start_date = buildStartDate(interval)
      let raw: Array<Record<string, unknown>>
      switch (asset) {
        case 'equity':
          raw = await equityClient.getHistorical({ symbol, start_date, interval })
          break
        case 'crypto':
          raw = await cryptoClient.getHistorical({ symbol, start_date, interval })
          break
        case 'currency':
          raw = await currencyClient.getHistorical({ symbol, start_date, interval })
          break
        case 'commodity':
          raw = await commodityClient.getSpotPrices({ symbol, start_date })
          break
      }
      const results = raw.filter(
        (d): d is Record<string, unknown> & OhlcvData =>
          d.close != null && d.open != null && d.high != null && d.low != null,
      ) as OhlcvData[]
      results.sort((a, b) => a.date.localeCompare(b.date))
      return results
    },
  }
}

// ---------------------------------------------------------------------------
// Build the description string listing all classifiers
// ---------------------------------------------------------------------------

const MODEL_DESCRIPTIONS = Object.entries(CLASSIFIER_DESCRIPTIONS)
  .map(([name, desc]) => `  - ${name}: ${desc}`)
  .join('\n')

// ---------------------------------------------------------------------------
// Tool factory
// ---------------------------------------------------------------------------

/**
 * Create the ML prediction tools.
 *
 * Accepts the same four data clients as `createAnalysisTools`, following the
 * established dependency-injection pattern.
 */
export function createPredictTools(
  equityClient: EquityClientLike,
  cryptoClient: CryptoClientLike,
  currencyClient: CurrencyClientLike,
  commodityClient: CommodityClientLike,
) {
  return {
    /**
     * predictPriceDirection — predict whether a security's price will go UP or DOWN.
     *
     * Supports multiple classifier backends.  The tool trains the selected model
     * on historical data each time it is called, using technical indicators as
     * features.  It returns a prediction with confidence, model evaluation
     * metrics, feature contribution analysis, and feature importance ranking.
     */
    predictPriceDirection: tool({
      description: [
        'Predict whether a security price will go UP or DOWN using a machine learning classifier.',
        '',
        'The tool:',
        '  1. Fetches historical OHLCV data for the specified symbol and interval.',
        '  2. Engineers features from technical indicators: SMA, EMA, RSI, Bollinger Bands, MACD, ATR, volume metrics, and price returns.',
        '  3. Trains the selected classifier on labelled historical data (UP vs DOWN).',
        '  4. Predicts the direction for the current bar and returns confidence + evaluation metrics.',
        '',
        'Supported classifiers (modelType parameter):',
        MODEL_DESCRIPTIONS,
        '',
        'Supported assets: equity, crypto, currency, commodity.',
        'The model evaluation metrics (accuracy, precision, recall, F1) are computed on a held-out test set.',
        'Feature contributions show which indicators had the most influence on the prediction.',
        'Feature importance shows the model-level ranking of indicator significance.',
        '',
        'Hyperparameter tuning (autoTune): when set to true, the tool performs random search over',
        'a classifier-specific search space with k-fold cross-validation (default 12 trials, 5 folds).',
        'The best configuration is retrained on the full dataset. The tuning report includes the best',
        'parameters found, the CV score, and the top trial results.',
      ].join('\n'),
      inputSchema: z.object({
        asset: z.enum(['equity', 'crypto', 'currency', 'commodity']).describe(
          'Asset class — determines which data source to use.',
        ),
        symbol: z.string().describe(
          'Ticker symbol, e.g. "AAPL", "BTCUSD", "EURUSD".',
        ),
        interval: z.string().describe(
          'K-line interval, e.g. "1d" (daily), "1h" (hourly), "1w" (weekly).',
        ),
        lookbackBars: z.number().int().min(20).max(200).default(50).describe(
          'Number of historical bars used as the lookback window for each feature row. Default: 50.',
        ),
        forwardBars: z.number().int().min(1).max(20).default(1).describe(
          'Number of bars into the future to define the prediction target. Default: 1 (next bar).',
        ),
        modelType: z.enum([
          'logistic-regression',
          'random-forest',
          'svm',
          'knn',
          'gradient-boosted-trees',
        ]).default('logistic-regression').describe(
          'Which classifier algorithm to train and use for prediction. ' +
          '"logistic-regression": fast linear baseline. ' +
          '"random-forest": ensemble of decision trees, handles non-linear patterns. ' +
          '"svm": support vector machine with RBF kernel. ' +
          '"knn": K-nearest neighbours, instance-based. ' +
          '"gradient-boosted-trees": sequential boosting, highest accuracy on tabular data. ' +
          'Default: "logistic-regression".',
        ),
        autoTune: z.boolean().default(false).describe(
          'When true, performs hyperparameter optimisation via random search (12 trials) with ' +
          '5-fold cross-validation before training the final model. Finds the best ' +
          'learning rate, regularisation, tree depth, etc. for the selected classifier. ' +
          'Returns a tuning report with best params and CV scores. Default: false.',
        ),
      }),
      execute: async ({ asset, symbol, interval, lookbackBars, forwardBars, modelType, autoTune }) => {
        // Build the indicator context for data access
        const context = buildContext(asset, equityClient, cryptoClient, currencyClient, commodityClient)

        // Assemble the prediction request
        const request: PredictionRequest = {
          symbol,
          asset,
          interval,
          lookbackBars,
          forwardBars,
          modelType: modelType as ClassifierType,
          autoTune: autoTune ?? false,
        }

        // Run the full pipeline: fetch data -> engineer features -> train model -> predict
        const result = await runPredictionPipeline(request, context)

        // Return a human-readable summary plus structured data
        return {
          summary: `${symbol} is predicted to go ${result.direction} ` +
            `(model: ${result.modelType}, ` +
            `confidence: ${(result.confidence * 100).toFixed(1)}%, ` +
            `raw probability: ${(result.rawProbability * 100).toFixed(1)}%` +
            (result.tuningReport?.tuned
              ? `, tuned (CV F1: ${(result.tuningReport.cvScore * 100).toFixed(1)}%, ${result.tuningReport.trialsEvaluated} trials)`
              : '') +
            `)`,
          prediction: {
            symbol: result.symbol,
            modelType: result.modelType,
            direction: result.direction,
            confidence: result.confidence,
            rawProbability: result.rawProbability,
          },
          modelEvaluation: {
            classifier: result.modelType,
            accuracy: Math.round(result.evaluation.accuracy * 10000) / 100,
            precision: Math.round(result.evaluation.precision * 10000) / 100,
            recall: Math.round(result.evaluation.recall * 10000) / 100,
            f1Score: Math.round(result.evaluation.f1 * 10000) / 100,
            confusionMatrix: result.evaluation.confusionMatrix,
          },
          topFeatureContributions: result.featureContributions.slice(0, 5).map((fc) => ({
            indicator: fc.name,
            value: Math.round(fc.value * 10000) / 10000,
            importance: Math.round(fc.weight * 10000) / 10000,
            contribution: Math.round(fc.value * fc.weight * 10000) / 10000,
          })),
          featureImportance: result.featureImportance?.slice(0, 10).map((fi) => ({
            indicator: fi.name,
            importance: Math.round(fi.importance * 10000) / 100,
          })),
          tuningReport: result.tuningReport ? {
            tuned: result.tuningReport.tuned,
            bestParams: result.tuningReport.bestParams,
            cvScore: Math.round(result.tuningReport.cvScore * 10000) / 100,
            trialsEvaluated: result.tuningReport.trialsEvaluated,
            topTrials: result.tuningReport.topTrials,
          } : undefined,
          metadata: {
            dataPoints: result.dataPoints,
            trainedAt: result.trainedAt,
          },
        }
      },
    }),
  }
}
