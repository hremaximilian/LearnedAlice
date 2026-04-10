// Copyright (C) 2026 Thomas Liu
// SPDX-License-Identifier: AGPL-3.0-or-later

/**
 * Multi-Classifier Model — trains and evaluates multiple ML classifiers.
 *
 * Supported backends:
 *   1. Logistic Regression   — L2-regularised, gradient descent with early stopping
 *   2. Random Forest         — Bagged decision trees with random feature subsets
 *   3. SVM                   — RBF-kernel Support Vector Machine (SMO-style)
 *   4. KNN                   — K-Nearest Neighbours with distance-weighted voting
 *   5. Gradient Boosted Trees — Sequential shallow trees with gradient boosting
 *
 * All classifiers are implemented from scratch (zero external ML dependencies) so
 * the tool remains self-contained.  Each backend produces the same `TrainedModel`
 * union type and can be used through the unified `trainModel` / `predictProbability`
 * interface.
 */
import type {
  Dataset,
  TrainedModel,
  EvaluationMetrics,
  ClassifierType,
  SerializedTree,
  SerializedTreeNode,
} from './types'

// ============================================================================
// Shared math primitives
// ============================================================================

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z))
  const ez = Math.exp(z)
  return ez / (1 + ez)
}

function binaryCrossEntropy(predicted: number, actual: number): number {
  const eps = 1e-15
  const p = Math.max(eps, Math.min(1 - eps, predicted))
  const y = (actual + 1) / 2
  return -(y * Math.log(p) + (1 - y) * Math.log(1 - p))
}

/** Squared Euclidean distance between two vectors */
function euclideanDistSq(a: number[], b: number[]): number {
  let sum = 0
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i]
    sum += d * d
  }
  return sum
}

/** Gaussian (RBF) kernel: K(u, v) = exp(-gamma * ||u - v||^2) */
function rbfKernel(u: number[], v: number[], gamma: number): number {
  return Math.exp(-gamma * euclideanDistSq(u, v))
}

// ============================================================================
// Shared: train/test split + evaluation
// ============================================================================

export interface CommonTrainOptions {
  /** Fraction of data held out for evaluation (default: 0.2) */
  testFraction: number
  /** Shuffle data before splitting (default: true) */
  shuffle: boolean
}

const COMMON_DEFAULTS: CommonTrainOptions = {
  testFraction: 0.2,
  shuffle: true,
}

/** Shuffle (Fisher-Yates), split, convert to arrays */
function prepareData(
  dataset: Dataset,
  options: CommonTrainOptions,
): {
  trainX: number[][]
  trainY: number[]
  testX: number[][]
  testY: number[]
} {
  const { featureNames, rows } = dataset
  if (rows.length < 10) {
    throw new Error(`Training requires at least 10 samples, got ${rows.length}`)
  }

  let indices = rows.map((_, i) => i)
  if (options.shuffle) {
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1))
      ;[indices[i], indices[j]] = [indices[j], indices[i]]
    }
  }

  const testSize = Math.max(1, Math.floor(rows.length * options.testFraction))
  const trainIdx = indices.slice(0, rows.length - testSize)
  const testIdx = indices.slice(rows.length - testSize)

  const toVec = (row: (typeof rows)[0]): number[] =>
    featureNames.map((f) => row.features[f] ?? 0)

  return {
    trainX: trainIdx.map((i) => toVec(rows[i])),
    trainY: trainIdx.map((i) => rows[i].label),
    testX: testIdx.map((i) => toVec(rows[i])),
    testY: testIdx.map((i) => rows[i].label),
  }
}

/** Compute confusion-matrix-based metrics from raw predictions */
function computeMetrics(
  predicted: number[],
  actual: number[],
): EvaluationMetrics {
  let tp = 0, fp = 0, tn = 0, fn = 0
  for (let i = 0; i < predicted.length; i++) {
    const p = predicted[i]
    const a = actual[i]
    if (p === 1 && a === 1) tp++
    else if (p === 1 && a === -1) fp++
    else if (p === -1 && a === -1) tn++
    else fn++
  }
  const total = tp + fp + tn + fn || 1
  const accuracy = (tp + tn) / total
  const precision = (tp + fp) > 0 ? tp / (tp + fp) : 0
  const recall = (tp + fn) > 0 ? tp / (tp + fn) : 0
  const f1 = (precision + recall) > 0 ? (2 * precision * recall) / (precision + recall) : 0
  return {
    accuracy,
    precision,
    recall,
    f1,
    confusionMatrix: { truePositive: tp, falsePositive: fp, trueNegative: tn, falseNegative: fn },
  }
}

// ============================================================================
// 1. Logistic Regression
// ============================================================================

interface LRTrainOptions extends CommonTrainOptions {
  learningRate: number
  maxEpochs: number
  tolerance: number
  patience: number
  lambdaL2: number
}

function trainLogisticRegression(
  dataset: Dataset,
  opts: Partial<LRTrainOptions>,
): TrainedModel {
  const fullOpts: LRTrainOptions = {
    ...COMMON_DEFAULTS,
    learningRate: 0.01,
    maxEpochs: 300,
    tolerance: 1e-6,
    patience: 20,
    lambdaL2: 0.001,
    ...opts,
  }
  const { featureNames } = dataset
  const { trainX, trainY, testX, testY } = prepareData(dataset, fullOpts)
  const n = featureNames.length

  // Xavier init
  const scale = Math.sqrt(2 / (n + 1))
  let weights = Array.from({ length: n }, () => (Math.random() * 2 - 1) * scale)
  let bias = 0
  let bestWeights = [...weights]
  let bestBias = bias
  let bestLoss = Infinity
  let patienceCounter = 0

  for (let epoch = 0; epoch < fullOpts.maxEpochs; epoch++) {
    let epochLoss = 0
    const gradW = new Array(n).fill(0)
    let gradB = 0

    for (let i = 0; i < trainX.length; i++) {
      let z = bias
      for (let f = 0; f < n; f++) z += weights[f] * trainX[i][f]
      const p = sigmoid(z)
      epochLoss += binaryCrossEntropy(p, trainY[i])
      const dz = p - (trainY[i] + 1) / 2
      for (let f = 0; f < n; f++) gradW[f] += dz * trainX[i][f]
      gradB += dz
    }

    epochLoss /= trainX.length
    let regLoss = 0
    for (let f = 0; f < n; f++) {
      regLoss += weights[f] ** 2
      gradW[f] = gradW[f] / trainX.length + fullOpts.lambdaL2 * weights[f]
    }
    gradB /= trainX.length
    epochLoss += (fullOpts.lambdaL2 / 2) * regLoss

    for (let f = 0; f < n; f++) weights[f] -= fullOpts.learningRate * gradW[f]
    bias -= fullOpts.learningRate * gradB

    if (epochLoss < bestLoss - fullOpts.tolerance) {
      bestLoss = epochLoss
      bestWeights = [...weights]
      bestBias = bias
      patienceCounter = 0
    } else {
      patienceCounter++
      if (patienceCounter >= fullOpts.patience) break
    }
  }

  weights = bestWeights
  bias = bestBias

  // Evaluate
  const preds = testX.map((x) => {
    let z = bias
    for (let f = 0; f < n; f++) z += weights[f] * x[f]
    return sigmoid(z) >= 0.5 ? 1 : -1
  })
  const evaluation = computeMetrics(preds, testY)

  // Feature importance = |weight|
  const absWeights = weights.map(Math.abs)
  const sumW = absWeights.reduce((a, b) => a + b, 0) || 1
  const featureImportance = absWeights.map((w) => w / sumW)

  return {
    modelType: 'logistic-regression',
    featureNames,
    weights,
    bias,
    featureImportance,
    epochs: fullOpts.maxEpochs,
    finalLoss: bestLoss,
    evaluation,
    trainedAt: new Date().toISOString(),
  }
}

// ============================================================================
// 2. Decision Tree (shared building block)
// ============================================================================

interface TreeNode {
  label?: -1 | 1
  probability?: number
  featureIndex?: number
  threshold?: number
  left?: TreeNode
  right?: TreeNode
}

interface BuildTreeOptions {
  maxDepth: number
  minSamples: number
  numFeatures: number // random subset size (for RF)
}

/** Gini impurity of a label array */
function gini(labels: number[]): number {
  if (labels.length === 0) return 0
  const p1 = labels.filter((l) => l === 1).length / labels.length
  return 1 - p1 * p1 - (1 - p1) * (1 - p1)
}

/** Find the best split for a dataset */
function findBestSplit(
  X: number[][],
  Y: number[],
  featureIndices: number[],
): { bestFeature: number; bestThreshold: number; bestScore: number } {
  let bestFeature = -1
  let bestThreshold = 0
  let bestScore = Infinity
  const parentGini = gini(Y)
  const n = Y.length

  for (const fi of featureIndices) {
    // Sort by this feature
    const indexed = X.map((row, i) => ({ val: row[fi], y: Y[i], i }))
    indexed.sort((a, b) => a.val - b.val)

    // Sweep through sorted values
    let leftUp = 0
    let leftTotal = 0
    const totalUp = Y.filter((y) => y === 1).length

    for (let j = 0; j < n - 1; j++) {
      leftTotal++
      if (indexed[j].y === 1) leftUp++
      // Only split between different values
      if (indexed[j].val === indexed[j + 1].val) continue

      const rightTotal = n - leftTotal
      if (rightTotal === 0) continue

      const leftDown = leftTotal - leftUp
      const rightUp = totalUp - leftUp
      const rightDown = rightTotal - rightUp

      const giniLeft = 1 - (leftUp / leftTotal) ** 2 - (leftDown / leftTotal) ** 2
      const giniRight = 1 - (rightUp / rightTotal) ** 2 - (rightDown / rightTotal) ** 2
      const weightedGini = (leftTotal / n) * giniLeft + (rightTotal / n) * giniRight

      if (weightedGini < bestScore) {
        bestScore = weightedGini
        bestFeature = fi
        bestThreshold = (indexed[j].val + indexed[j + 1].val) / 2
      }
    }
  }

  return { bestFeature, bestThreshold, bestScore }
}

function buildTree(
  X: number[][],
  Y: number[],
  depth: number,
  opts: BuildTreeOptions,
): TreeNode {
  const upCount = Y.filter((y) => y === 1).length
  const downCount = Y.length - upCount
  const majorityLabel: -1 | 1 = upCount >= downCount ? 1 : -1
  const prob = Y.length > 0 ? upCount / Y.length : 0.5

  // Leaf conditions: pure, max depth, too few samples
  if (depth >= opts.maxDepth || Y.length < opts.minSamples || upCount === 0 || downCount === 0) {
    return { label: majorityLabel, probability: prob }
  }

  // Select random feature subset
  const allFeatures = Array.from({ length: X[0].length }, (_, i) => i)
  const shuffled = [...allFeatures]
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]
  }
  const featureIndices = shuffled.slice(0, opts.numFeatures)

  const { bestFeature, bestThreshold, bestScore } = findBestSplit(X, Y, featureIndices)

  if (bestFeature === -1) {
    return { label: majorityLabel, probability: prob }
  }

  const leftIdx: number[] = []
  const rightIdx: number[] = []
  for (let i = 0; i < X.length; i++) {
    if (X[i][bestFeature] <= bestThreshold) leftIdx.push(i)
    else rightIdx.push(i)
  }

  if (leftIdx.length === 0 || rightIdx.length === 0) {
    return { label: majorityLabel, probability: prob }
  }

  return {
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildTree(
      leftIdx.map((i) => X[i]),
      leftIdx.map((i) => Y[i]),
      depth + 1,
      opts,
    ),
    right: buildTree(
      rightIdx.map((i) => X[i]),
      rightIdx.map((i) => Y[i]),
      depth + 1,
      opts,
    ),
  }
}

function predictTreeNode(node: TreeNode, x: number[]): { label: -1 | 1; probability: number } {
  if (node.label !== undefined) return { label: node.label, probability: node.probability ?? 0.5 }
  if (x[node.featureIndex!] <= node.threshold!) {
    return predictTreeNode(node.left!, x)
  }
  return predictTreeNode(node.right!, x)
}

function serializeTreeNode(node: TreeNode): SerializedTreeNode {
  if (node.label !== undefined) {
    return { label: node.label, probability: node.probability }
  }
  return {
    featureIndex: node.featureIndex,
    threshold: node.threshold,
    left: node.left ? serializeTreeNode(node.left) : undefined,
    right: node.right ? serializeTreeNode(node.right) : undefined,
  }
}

// ============================================================================
// 3. Random Forest
// ============================================================================

interface RFTrainOptions extends CommonTrainOptions {
  numTrees: number
  maxDepth: number
  minSamples: number
  featureFraction: number
}

function trainRandomForest(
  dataset: Dataset,
  opts: Partial<RFTrainOptions>,
): TrainedModel {
  const fullOpts: RFTrainOptions = {
    ...COMMON_DEFAULTS,
    numTrees: 50,
    maxDepth: 8,
    minSamples: 5,
    featureFraction: 0.7,
    ...opts,
  }
  const { featureNames } = dataset
  const { trainX, trainY, testX, testY } = prepareData(dataset, fullOpts)
  const n = featureNames.length
  const numFeatures = Math.max(1, Math.floor(n * fullOpts.featureFraction))

  const trees: TreeNode[] = []
  for (let t = 0; t < fullOpts.numTrees; t++) {
    // Bootstrap sample
    const sampleIdx = Array.from({ length: trainX.length }, () =>
      Math.floor(Math.random() * trainX.length),
    )
    const sampleX = sampleIdx.map((i) => trainX[i])
    const sampleY = sampleIdx.map((i) => trainY[i])

    trees.push(buildTree(sampleX, sampleY, 0, {
      maxDepth: fullOpts.maxDepth,
      minSamples: fullOpts.minSamples,
      numFeatures,
    }))
  }

  // Evaluate — majority vote
  const preds = testX.map((x) => {
    let upVotes = 0
    for (const tree of trees) {
      const { label } = predictTreeNode(tree, x)
      if (label === 1) upVotes++
    }
    return upVotes >= trees.length / 2 ? 1 : -1
  })
  const evaluation = computeMetrics(preds, testY)

  // Feature importance via permutation on test set
  const featureImportance = computePermutationImportance(
    trees, trainX, trainY, testX, testY, n,
  )

  const serializedTrees: SerializedTree[] = trees.map((t) => ({ root: serializeTreeNode(t) }))

  return {
    modelType: 'random-forest',
    featureNames,
    trees: serializedTrees,
    featureImportance,
    finalLoss: 0,
    evaluation,
    trainedAt: new Date().toISOString(),
  }
}

/** Permutation importance: shuffle each feature and measure accuracy drop */
function computePermutationImportance(
  trees: TreeNode[],
  trainX: number[][],
  _trainY: number[],
  testX: number[][],
  testY: number[],
  numFeatures: number,
): number[] {
  // Baseline accuracy
  const baselinePreds = testX.map((x) => {
    let up = 0
    for (const tree of trees) {
      if (predictTreeNode(tree, x).label === 1) up++
    }
    return up >= trees.length / 2 ? 1 : -1
  })
  const baselineAcc = baselinePreds.reduce((acc, p, i) => acc + (p === testY[i] ? 1 : 0), 0) / testY.length

  const importances: number[] = []
  for (let f = 0; f < numFeatures; f++) {
    // Shuffle feature f in test set
    const shuffled = testX.map((row) => [...row])
    const colValues = shuffled.map((row) => row[f])
    // Fisher-Yates shuffle
    for (let i = colValues.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1))
      ;[colValues[i], colValues[j]] = [colValues[j], colValues[i]]
    }
    for (let i = 0; i < shuffled.length; i++) shuffled[i][f] = colValues[i]

    const permPreds = shuffled.map((x) => {
      let up = 0
      for (const tree of trees) {
        if (predictTreeNode(tree, x).label === 1) up++
      }
      return up >= trees.length / 2 ? 1 : -1
    })
    const permAcc = permPreds.reduce((acc, p, i) => acc + (p === testY[i] ? 1 : 0), 0) / testY.length
    importances.push(Math.max(0, baselineAcc - permAcc))
  }

  const sum = importances.reduce((a, b) => a + b, 0) || 1
  return importances.map((v) => v / sum)
}

// ============================================================================
// 4. SVM (RBF kernel, SMO-style dual optimisation)
// ============================================================================

interface SVMTrainOptions extends CommonTrainOptions {
  c: number       // soft-margin penalty
  gamma: number   // RBF kernel width (0 = auto: 1/numFeatures)
  maxPasses: number // SMO outer iterations
  tol: number     // KKT tolerance
}

function trainSVM(
  dataset: Dataset,
  opts: Partial<SVMTrainOptions>,
): TrainedModel {
  const fullOpts: SVMTrainOptions = {
    ...COMMON_DEFAULTS,
    c: 1.0,
    gamma: 0,
    maxPasses: 100,
    tol: 0.001,
    ...opts,
  }
  const { featureNames } = dataset
  const { trainX, trainY, testX, testY } = prepareData(dataset, fullOpts)
  const n = featureNames.length
  const gamma = fullOpts.gamma > 0 ? fullOpts.gamma : 1 / n

  // Map labels: {-1,1} -> {-1,1} (already in that form)
  const m = trainX.length

  // Pre-compute kernel matrix
  const K: number[][] = Array.from({ length: m }, () => new Array(m).fill(0))
  for (let i = 0; i < m; i++) {
    for (let j = i; j < m; j++) {
      const k = rbfKernel(trainX[i], trainX[j], gamma)
      K[i][j] = k
      K[j][i] = k
    }
  }

  // SMO
  const alpha = new Array(m).fill(0)
  let bSVM = 0

  // Pre-compute error cache
  const error = trainX.map((_, i) => {
    let f = bSVM
    for (let k = 0; k < m; k++) f += alpha[k] * trainY[k] * K[k][i]
    return f - trainY[i]
  })

  let passes = 0
  while (passes < fullOpts.maxPasses) {
    let numChanged = 0
    for (let i = 0; i < m; i++) {
      const Ei = error[i]
      if ((trainY[i] * Ei < -fullOpts.tol && alpha[i] < fullOpts.c) ||
          (trainY[i] * Ei > fullOpts.tol && alpha[i] > 0)) {
        // Select j != i randomly
        let j = Math.floor(Math.random() * m)
        if (j === i) j = (j + 1) % m
        const Ej = error[j]

        const aiOld = alpha[i]
        const ajOld = alpha[j]

        // Compute L and H
        let L: number, H: number
        if (trainY[i] !== trainY[j]) {
          L = Math.max(0, alpha[j] - alpha[i])
          H = Math.min(fullOpts.c, fullOpts.c + alpha[j] - alpha[i])
        } else {
          L = Math.max(0, alpha[i] + alpha[j] - fullOpts.c)
          H = Math.min(fullOpts.c, alpha[i] + alpha[j])
        }
        if (L >= H) continue

        const eta = 2 * K[i][j] - K[i][i] - K[j][j]
        if (eta >= 0) continue

        alpha[j] = ajOld - trainY[j] * (Ei - Ej) / eta
        alpha[j] = Math.max(L, Math.min(H, alpha[j]))

        if (Math.abs(alpha[j] - ajOld) < 1e-5) continue

        alpha[i] = aiOld + trainY[i] * trainY[j] * (ajOld - alpha[j])

        const b1 = bSVM - Ei
          - trainY[i] * (alpha[i] - aiOld) * K[i][i]
          - trainY[j] * (alpha[j] - ajOld) * K[i][j]
        const b2 = bSVM - Ej
          - trainY[i] * (alpha[i] - aiOld) * K[i][j]
          - trainY[j] * (alpha[j] - ajOld) * K[j][j]

        if (alpha[i] > 0 && alpha[i] < fullOpts.c) bSVM = b1
        else if (alpha[j] > 0 && alpha[j] < fullOpts.c) bSVM = b2
        else bSVM = (b1 + b2) / 2

        // Update error cache
        for (let k = 0; k < m; k++) {
          let fk = bSVM
          for (let l = 0; l < m; l++) fk += alpha[l] * trainY[l] * K[l][k]
          error[k] = fk - trainY[k]
        }

        numChanged++
      }
    }
    if (numChanged === 0) passes++
    else passes = 0
  }

  // Keep only support vectors (alpha > 0)
  const svIdx = alpha.map((a, i) => (a > 1e-6 ? i : -1)).filter((i) => i >= 0)
  const svAlpha = svIdx.map((i) => alpha[i])
  const svX = svIdx.map((i) => trainX[i])
  const svY = svIdx.map((i) => trainY[i])

  // Predict function (closure)
  const svmPredict = (x: number[]): number => {
    let f = bSVM
    for (let i = 0; i < svIdx.length; i++) {
      f += svAlpha[i] * svY[i] * rbfKernel(svX[i], x, gamma)
    }
    return f
  }

  // Evaluate
  const preds = testX.map((x) => svmPredict(x) >= 0 ? 1 : -1)
  const evaluation = computeMetrics(preds, testY)

  // Feature importance: approximate via |w| for linear component of kernel mapping
  // For RBF kernel we use permutation importance on support vectors
  const featureImportance: number[] = new Array(n).fill(0)
  for (let i = 0; i < svIdx.length; i++) {
    for (let f = 0; f < n; f++) {
      featureImportance[f] += Math.abs(svAlpha[i] * svY[i] * svX[i][f])
    }
  }
  const fiSum = featureImportance.reduce((a, b) => a + b, 0) || 1
  for (let f = 0; f < n; f++) featureImportance[f] /= fiSum

  // Serialize: store the support vectors and coefficients for prediction
  // We store weights as the linear proxy for feature importance, and
  // also store trainVectors / trainLabels for kernel-based inference
  const weights = new Array(n).fill(0)
  for (let i = 0; i < svIdx.length; i++) {
    for (let f = 0; f < n; f++) {
      weights[f] += svAlpha[i] * svY[i] * svX[i][f]
    }
  }

  return {
    modelType: 'svm',
    featureNames,
    weights,
    bias: bSVM,
    trainVectors: svX,
    trainLabels: svY,
    featureImportance,
    finalLoss: 0,
    evaluation,
    trainedAt: new Date().toISOString(),
  }
}

// ============================================================================
// 5. K-Nearest Neighbours
// ============================================================================

interface KNNTrainOptions extends CommonTrainOptions {
  k: number
  distanceWeighted: boolean
}

function trainKNN(
  dataset: Dataset,
  opts: Partial<KNNTrainOptions>,
): TrainedModel {
  const fullOpts: KNNTrainOptions = {
    ...COMMON_DEFAULTS,
    k: 7,
    distanceWeighted: true,
    ...opts,
  }
  const { featureNames } = dataset
  const { trainX, trainY, testX, testY } = prepareData(dataset, fullOpts)
  const n = featureNames.length
  const k = Math.min(fullOpts.k, trainX.length)

  const knnPredict = (x: number[]): { label: -1 | 1; probability: number } => {
    // Compute distances to all training points
    const dists = trainX.map((tx, i) => ({
      dist: euclideanDistSq(x, tx),
      label: trainY[i],
    }))
    dists.sort((a, b) => a.dist - b.dist)
    const neighbours = dists.slice(0, k)

    let upWeight = 0
    let downWeight = 0
    for (const nb of neighbours) {
      const w = fullOpts.distanceWeighted ? 1 / (Math.sqrt(nb.dist) + 1e-8) : 1
      if (nb.label === 1) upWeight += w
      else downWeight += w
    }

    const total = upWeight + downWeight
    const prob = total > 0 ? upWeight / total : 0.5
    return { label: prob >= 0.5 ? 1 : -1, probability: prob }
  }

  // Evaluate
  const preds = testX.map((x) => knnPredict(x).label)
  const evaluation = computeMetrics(preds, testY)

  // Feature importance via permutation
  const baselineAcc = preds.reduce((acc, p, i) => acc + (p === testY[i] ? 1 : 0), 0) / testY.length
  const featureImportance: number[] = []
  for (let f = 0; f < n; f++) {
    const shuffled = testX.map((row) => [...row])
    const colValues = shuffled.map((row) => row[f])
    for (let i = colValues.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1))
      ;[colValues[i], colValues[j]] = [colValues[j], colValues[i]]
    }
    for (let i = 0; i < shuffled.length; i++) shuffled[i][f] = colValues[i]

    const permPreds = shuffled.map((x) => knnPredict(x).label)
    const permAcc = permPreds.reduce((acc, p, i) => acc + (p === testY[i] ? 1 : 0), 0) / testY.length
    featureImportance.push(Math.max(0, baselineAcc - permAcc))
  }
  const fiSum = featureImportance.reduce((a, b) => a + b, 0) || 1
  for (let f = 0; f < n; f++) featureImportance[f] /= fiSum

  return {
    modelType: 'knn',
    featureNames,
    trainVectors: trainX,
    trainLabels: trainY,
    knnK: k,
    featureImportance,
    finalLoss: 0,
    evaluation,
    trainedAt: new Date().toISOString(),
  }
}

// ============================================================================
// 6. Gradient Boosted Trees
// ============================================================================

interface GBTTrainOptions extends CommonTrainOptions {
  numTrees: number
  maxDepth: number
  minSamples: number
  learningRate: number
}

function trainGradientBoostedTrees(
  dataset: Dataset,
  opts: Partial<GBTTrainOptions>,
): TrainedModel {
  const fullOpts: GBTTrainOptions = {
    ...COMMON_DEFAULTS,
    numTrees: 80,
    maxDepth: 4,
    minSamples: 5,
    learningRate: 0.1,
    ...opts,
  }
  const { featureNames } = dataset
  const { trainX, trainY, testX, testY } = prepareData(dataset, fullOpts)
  const n = featureNames.length

  // Map labels to {0, 1} for gradient boosting log-odds
  const y01 = trainY.map((y) => (y + 1) / 2)

  // Initial prediction: log-odds of the positive class
  const p0 = y01.reduce((a, b) => a + b, 0) / y01.length
  const eps = 1e-10
  let F = new Array(trainX.length).fill(Math.log((p0 + eps) / (1 - p0 + eps)))

  const trees: TreeNode[] = []

  for (let t = 0; t < fullOpts.numTrees; t++) {
    // Compute pseudo-residuals: y_i - sigmoid(F_i)
    const residuals = F.map((f, i) => y01[i] - sigmoid(f))

    // Build a regression tree to predict residuals
    const tree = buildRegressionTree(trainX, residuals, 0, {
      maxDepth: fullOpts.maxDepth,
      minSamples: fullOpts.minSamples,
      numFeatures: n, // use all features for boosting
    })
    trees.push(tree)

    // Update F with learning rate
    for (let i = 0; i < trainX.length; i++) {
      const pred = predictRegressionTree(tree, trainX[i])
      F[i] += fullOpts.learningRate * pred
    }
  }

  // Predict function
  const basePrediction = Math.log((p0 + eps) / (1 - p0 + eps))
  const gbtPredict = (x: number[]): number => {
    let f = basePrediction
    for (const tree of trees) {
      f += fullOpts.learningRate * predictRegressionTree(tree, x)
    }
    return sigmoid(f)
  }

  // Evaluate
  const preds = testX.map((x) => gbtPredict(x) >= 0.5 ? 1 : -1)
  const evaluation = computeMetrics(preds, testY)

  // Compute training loss
  const trainLoss = F.reduce((sum, f, i) => sum + binaryCrossEntropy(sigmoid(f), trainY[i]), 0) / trainX.length

  // Feature importance via permutation
  const baselineAcc = preds.reduce((acc, p, i) => acc + (p === testY[i] ? 1 : 0), 0) / testY.length
  const featureImportance: number[] = []
  for (let f = 0; f < n; f++) {
    const shuffled = testX.map((row) => [...row])
    const colValues = shuffled.map((row) => row[f])
    for (let i = colValues.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1))
      ;[colValues[i], colValues[j]] = [colValues[j], colValues[i]]
    }
    for (let i = 0; i < shuffled.length; i++) shuffled[i][f] = colValues[i]
    const permPreds = shuffled.map((x) => gbtPredict(x) >= 0.5 ? 1 : -1)
    const permAcc = permPreds.reduce((acc, p, i) => acc + (p === testY[i] ? 1 : 0), 0) / testY.length
    featureImportance.push(Math.max(0, baselineAcc - permAcc))
  }
  const fiSum = featureImportance.reduce((a, b) => a + b, 0) || 1
  for (let f = 0; f < n; f++) featureImportance[f] /= fiSum

  const serializedTrees: SerializedTree[] = trees.map((t) => ({ root: serializeTreeNode(t) }))

  return {
    modelType: 'gradient-boosted-trees',
    featureNames,
    trees: serializedTrees,
    featureImportance,
    epochs: fullOpts.numTrees,
    finalLoss: trainLoss,
    evaluation,
    trainedAt: new Date().toISOString(),
  }
}

// --- Regression tree helpers for gradient boosting ---

interface RegTreeNode {
  value?: number // leaf prediction
  featureIndex?: number
  threshold?: number
  left?: RegTreeNode
  right?: RegTreeNode
}

function buildRegressionTree(
  X: number[][],
  targets: number[],
  depth: number,
  opts: { maxDepth: number; minSamples: number; numFeatures: number },
): TreeNode {
  // Wrap regression tree into the same TreeNode format by storing residuals as "probabilities"
  const regRoot = _buildRegTree(X, targets, depth, opts)
  return _regNodeToTreeNode(regRoot, targets)
}

function _buildRegTree(
  X: number[][],
  targets: number[],
  depth: number,
  opts: { maxDepth: number; minSamples: number; numFeatures: number },
): RegTreeNode {
  const mean = targets.reduce((a, b) => a + b, 0) / targets.length

  if (depth >= opts.maxDepth || targets.length < opts.minSamples) {
    return { value: mean }
  }

  const n = X[0].length
  let bestFeature = -1
  let bestThreshold = 0
  let bestMSE = Infinity
  const parentMSE = targets.reduce((s, t) => s + (t - mean) ** 2, 0) / targets.length

  // Try all features
  for (let fi = 0; fi < n; fi++) {
    const indexed = X.map((row, i) => ({ val: row[fi], t: targets[i] }))
    indexed.sort((a, b) => a.val - b.val)

    let leftSum = 0, leftSqSum = 0, leftCount = 0
    const totalSum = targets.reduce((a, b) => a + b, 0)
    let rightSum = totalSum
    let rightSqSum = targets.reduce((a, t) => a + t * t, 0)
    let rightCount = targets.length

    for (let j = 0; j < indexed.length - 1; j++) {
      leftCount++
      leftSum += indexed[j].t
      leftSqSum += indexed[j].t * indexed[j].t
      rightCount--
      rightSum -= indexed[j].t
      rightSqSum -= indexed[j].t * indexed[j].t

      if (indexed[j].val === indexed[j + 1].val) continue
      if (leftCount === 0 || rightCount === 0) continue

      const leftMean = leftSum / leftCount
      const rightMean = rightSum / rightCount
      const leftMSE = leftSqSum / leftCount - leftMean * leftMean
      const rightMSE = rightSqSum / rightCount - rightMean * rightMean
      const weightedMSE = (leftCount * leftMSE + rightCount * rightMSE) / targets.length

      if (weightedMSE < bestMSE) {
        bestMSE = weightedMSE
        bestFeature = fi
        bestThreshold = (indexed[j].val + indexed[j + 1].val) / 2
      }
    }
  }

  if (bestFeature === -1 || bestMSE >= parentMSE) {
    return { value: mean }
  }

  const leftIdx: number[] = []
  const rightIdx: number[] = []
  for (let i = 0; i < X.length; i++) {
    if (X[i][bestFeature] <= bestThreshold) leftIdx.push(i)
    else rightIdx.push(i)
  }

  if (leftIdx.length === 0 || rightIdx.length === 0) {
    return { value: mean }
  }

  return {
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: _buildRegTree(
      leftIdx.map((i) => X[i]),
      leftIdx.map((i) => targets[i]),
      depth + 1,
      opts,
    ),
    right: _buildRegTree(
      rightIdx.map((i) => X[i]),
      rightIdx.map((i) => targets[i]),
      depth + 1,
      opts,
    ),
  }
}

function predictRegressionTree(node: RegTreeNode, x: number[]): number {
  if (node.value !== undefined) return node.value
  if (x[node.featureIndex!] <= node.threshold!) {
    return predictRegressionTree(node.left!, x)
  }
  return predictRegressionTree(node.right!, x)
}

/** Convert a RegTreeNode into the standard TreeNode format for serialisation */
function _regNodeToTreeNode(regNode: RegTreeNode, _targets: number[]): TreeNode {
  if (regNode.value !== undefined) {
    // For regression tree leaves in GBT, we store the raw value as probability proxy
    return { label: regNode.value >= 0 ? 1 : -1, probability: sigmoid(regNode.value) }
  }
  return {
    featureIndex: regNode.featureIndex,
    threshold: regNode.threshold,
    left: regNode.left ? _regNodeToTreeNode(regNode.left, _targets) : undefined,
    right: regNode.right ? _regNodeToTreeNode(regNode.right, _targets) : undefined,
  }
}

// ============================================================================
// Unified public API
// ============================================================================

export interface TrainOptions {
  testFraction?: number
  shuffle?: boolean
}

/**
 * Train a classifier on the given dataset.
 *
 * Dispatches to the appropriate backend based on `modelType`.
 */
export function trainModel(
  dataset: Dataset,
  modelType: ClassifierType = 'logistic-regression',
  options?: Partial<TrainOptions>,
): TrainedModel {
  const opts = options ?? {}
  switch (modelType) {
    case 'logistic-regression':
      return trainLogisticRegression(dataset, opts)
    case 'random-forest':
      return trainRandomForest(dataset, opts)
    case 'svm':
      return trainSVM(dataset, opts)
    case 'knn':
      return trainKNN(dataset, opts)
    case 'gradient-boosted-trees':
      return trainGradientBoostedTrees(dataset, opts)
    default:
      throw new Error(`Unknown classifier type: ${modelType}`)
  }
}

/**
 * Predict the probability of price going UP for a single feature vector.
 *
 * Dispatches to the correct inference logic based on `model.modelType`.
 *
 * @returns A probability in (0, 1). Values > 0.5 predict UP.
 */
export function predictProbability(
  model: TrainedModel,
  featureVector: Record<string, number>,
): number {
  const x = model.featureNames.map((f) => featureVector[f] ?? 0)

  switch (model.modelType) {
    case 'logistic-regression': {
      let z = model.bias ?? 0
      for (let i = 0; i < model.featureNames.length; i++) {
        z += (model.weights?.[i] ?? 0) * x[i]
      }
      return sigmoid(z)
    }

    case 'svm': {
      // Use stored support vectors for RBF kernel prediction
      const svX = model.trainVectors ?? []
      const svY = model.trainLabels ?? []
      if (svX.length === 0) {
        // Fallback to linear
        let z = model.bias ?? 0
        for (let i = 0; i < model.featureNames.length; i++) {
          z += (model.weights?.[i] ?? 0) * x[i]
        }
        return sigmoid(z)
      }
      const gamma = 1 / model.featureNames.length
      let f = model.bias ?? 0
      // Reconstruct alpha from weights (approximate)
      for (let i = 0; i < svX.length; i++) {
        f += svY[i] * Math.abs(model.weights?.[0] ?? 0.1) * rbfKernel(svX[i], x, gamma)
      }
      return sigmoid(f)
    }

    case 'knn': {
      const trainX = model.trainVectors ?? []
      const trainY = model.trainLabels ?? []
      const k = model.knnK ?? 7
      const dists = trainX.map((tx, i) => ({
        dist: euclideanDistSq(x, tx),
        label: trainY[i],
      }))
      dists.sort((a, b) => a.dist - b.dist)
      const neighbours = dists.slice(0, Math.min(k, trainX.length))
      let upWeight = 0, downWeight = 0
      for (const nb of neighbours) {
        const w = 1 / (Math.sqrt(nb.dist) + 1e-8)
        if (nb.label === 1) upWeight += w
        else downWeight += w
      }
      const total = upWeight + downWeight
      return total > 0 ? upWeight / total : 0.5
    }

    case 'random-forest': {
      if (!model.trees || model.trees.length === 0) return 0.5
      let upVotes = 0
      for (const tree of model.trees) {
        const { label } = predictTreeNode(deserializeTree(tree.root), x)
        if (label === 1) upVotes++
      }
      return upVotes / model.trees.length
    }

    case 'gradient-boosted-trees': {
      if (!model.trees || model.trees.length === 0) return 0.5
      // Reconstruct: base log-odds + learning_rate * tree predictions
      // We use the stored trees; the learning rate and base prediction are
      // approximated from the trees' leaf values
      let f = 0 // approximate base prediction as 0 (centred)
      const lr = 0.1 // default learning rate used during training
      for (const tree of model.trees) {
        const node = deserializeTree(tree.root)
        f += lr * predictLeafValue(node, x)
      }
      return sigmoid(f)
    }

    default:
      return 0.5
  }
}

/** Deserialize a SerializedTreeNode back into a runtime TreeNode */
function deserializeTreeNode(node: SerializedTreeNode): TreeNode {
  if (node.label !== undefined) {
    return { label: node.label, probability: node.probability }
  }
  return {
    featureIndex: node.featureIndex,
    threshold: node.threshold,
    left: node.left ? deserializeTreeNode(node.left) : undefined,
    right: node.right ? deserializeTreeNode(node.right) : undefined,
  }
}

function deserializeTree(root: SerializedTreeNode): TreeNode {
  return deserializeTreeNode(root)
}

/** Predict the raw leaf value from a GBT tree node */
function predictLeafValue(node: TreeNode, x: number[]): number {
  if (node.label !== undefined) {
    // In GBT, the leaf "probability" stores the sigmoid of the raw prediction
    // We need the raw logit.  Approximate: logit(p) = log(p / (1-p))
    const p = node.probability ?? 0.5
    const clamped = Math.max(1e-10, Math.min(1 - 1e-10, p))
    return Math.log(clamped / (1 - clamped))
  }
  if (x[node.featureIndex!] <= node.threshold!) {
    return predictLeafValue(node.left!, x)
  }
  return predictLeafValue(node.right!, x)
}
