/**
 * Prediction barrel export — public API for the prediction subsystem.
 */
export { runPredictionPipeline } from './pipeline'
export { buildDataset, computeWindowFeatures } from './feature-engineer'
export { trainModel, predictProbability } from './model'
export { tuneModel } from './tuner'
export type { TuneOptions, TuneTrial, TuningResult } from './tuner'
export {
  CLASSIFIER_TYPES,
  CLASSIFIER_DESCRIPTIONS,
} from './types'
export type {
  ClassifierType,
  PredictionRequest,
  PredictionResult,
  TrainedModel,
  EvaluationMetrics,
  ConfusionMatrix,
  FeatureRow,
  Dataset,
  SerializedTree,
  SerializedTreeNode,
} from './types'
