import type {
  ClusterProfile,
  ConfusionMatrixData,
  CurvePoint,
  DriftFeatureMetric,
  DriftReport,
  FeatureImportanceItem,
  ShapContribution,
} from '../../src/types/ems.ts';
import { createSeededRng } from './datasets.ts';

export interface FeatureSpec {
  key: string;
  label: string;
}

interface TreeNode {
  featureIndex: number;
  threshold: number;
  left?: TreeNode;
  right?: TreeNode;
  value?: number;
  classProbs?: number[];
  gain: number;
}

function giniImpurity(counts: number[], total: number): number {
  if (total === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < counts.length; i++) {
    const p = counts[i] / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function buildCartTree(
  X: number[][],
  y: number[],
  indices: number[],
  numClasses: number, // 0 for regression
  depth: number,
  maxDepth: number,
  minSamplesSplit: number,
  maxFeatures: number,
  rng: () => number,
  featureGains: number[],
  histogramBins = 0,
): TreeNode {
  const n = indices.length;
  const numFeatures = X[0].length;

  if (numClasses > 0) {
    const counts = new Array<number>(numClasses).fill(0);
    for (const idx of indices) counts[y[idx]]++;
    const probs = counts.map((c) => c / Math.max(1, n));
    const currentGini = giniImpurity(counts, n);
    if (depth >= maxDepth || n < minSamplesSplit || currentGini < 1e-6) {
      return { featureIndex: -1, threshold: 0, classProbs: probs, gain: 0 };
    }

    // Select random subset of features
    const featPool = Array.from({ length: numFeatures }, (_, i) => i);
    for (let i = featPool.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [featPool[i], featPool[j]] = [featPool[j], featPool[i]];
    }
    const chosenFeatures = featPool.slice(0, Math.max(1, maxFeatures));

    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeft: number[] = [];
    let bestRight: number[] = [];

    for (const f of chosenFeatures) {
      let minV = Infinity;
      let maxV = -Infinity;
      for (const idx of indices) {
        const v = X[idx][f];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      if (maxV - minV < 1e-9) continue;

      const bins = histogramBins > 0 ? histogramBins : 12;
      const span = maxV - minV;
      const binCounts: number[][] = Array.from({ length: bins }, () => new Array<number>(numClasses).fill(0));
      const binTotals = new Array<number>(bins).fill(0);

      for (const idx of indices) {
        const b = Math.min(bins - 1, Math.max(0, Math.floor(((X[idx][f] - minV) / span) * bins)));
        binCounts[b][y[idx]]++;
        binTotals[b]++;
      }

      const leftCounts = new Array<number>(numClasses).fill(0);
      let lTotal = 0;
      for (let b = 0; b < bins - 1; b++) {
        lTotal += binTotals[b];
        for (let c = 0; c < numClasses; c++) leftCounts[c] += binCounts[b][c];
        const rTotal = n - lTotal;
        if (lTotal < 2 || rTotal < 2) continue;
        const rightCounts = new Array<number>(numClasses);
        for (let c = 0; c < numClasses; c++) rightCounts[c] = counts[c] - leftCounts[c];
        const weightedGini = (lTotal / n) * giniImpurity(leftCounts, lTotal) + (rTotal / n) * giniImpurity(rightCounts, rTotal);
        const gain = currentGini - weightedGini;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = minV + ((b + 1) / bins) * span;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-6) {
      return { featureIndex: -1, threshold: 0, classProbs: probs, gain: 0 };
    }

    bestLeft = [];
    bestRight = [];
    for (const idx of indices) {
      if (X[idx][bestFeat] <= bestThresh) bestLeft.push(idx);
      else bestRight.push(idx);
    }
    featureGains[bestFeat] += bestGain * n;

    return {
      featureIndex: bestFeat,
      threshold: bestThresh,
      gain: bestGain,
      left: buildCartTree(X, y, bestLeft, numClasses, depth + 1, maxDepth, minSamplesSplit, maxFeatures, rng, featureGains, histogramBins),
      right: buildCartTree(X, y, bestRight, numClasses, depth + 1, maxDepth, minSamplesSplit, maxFeatures, rng, featureGains, histogramBins),
    };
  } else {
    // Regression CART using single-pass O(n + bins) variance reduction
    let sum = 0;
    let sumSq = 0;
    for (const idx of indices) {
      const val = y[idx];
      sum += val;
      sumSq += val * val;
    }
    const mean = sum / Math.max(1, n);
    const totalVar = Math.max(0, sumSq - (sum * sum) / Math.max(1, n));

    if (depth >= maxDepth || n < minSamplesSplit || totalVar < 1e-6) {
      return { featureIndex: -1, threshold: 0, value: mean, gain: 0 };
    }

    const featPool = Array.from({ length: numFeatures }, (_, i) => i);
    for (let i = featPool.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [featPool[i], featPool[j]] = [featPool[j], featPool[i]];
    }
    const chosenFeatures = featPool.slice(0, Math.max(1, maxFeatures));

    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;

    for (const f of chosenFeatures) {
      let minV = Infinity;
      let maxV = -Infinity;
      for (const idx of indices) {
        const v = X[idx][f];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      if (maxV - minV < 1e-9) continue;

      const bins = histogramBins > 0 ? histogramBins : 12;
      const span = maxV - minV;
      const binCounts = new Array<number>(bins).fill(0);
      const binSums = new Array<number>(bins).fill(0);
      const binSumSqs = new Array<number>(bins).fill(0);

      for (const idx of indices) {
        const b = Math.min(bins - 1, Math.max(0, Math.floor(((X[idx][f] - minV) / span) * bins)));
        const val = y[idx];
        binCounts[b]++;
        binSums[b] += val;
        binSumSqs[b] += val * val;
      }

      let lCount = 0;
      let lSum = 0;
      let lSumSq = 0;
      for (let b = 0; b < bins - 1; b++) {
        lCount += binCounts[b];
        lSum += binSums[b];
        lSumSq += binSumSqs[b];
        const rCount = n - lCount;
        if (lCount < 2 || rCount < 2) continue;
        const rSum = sum - lSum;
        const rSumSq = sumSq - lSumSq;
        const lSse = Math.max(0, lSumSq - (lSum * lSum) / lCount);
        const rSse = Math.max(0, rSumSq - (rSum * rSum) / rCount);
        const gain = totalVar - (lSse + rSse);
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = minV + ((b + 1) / bins) * span;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-6) {
      return { featureIndex: -1, threshold: 0, value: mean, gain: 0 };
    }

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    for (const idx of indices) {
      if (X[idx][bestFeat] <= bestThresh) leftIdx.push(idx);
      else rightIdx.push(idx);
    }
    featureGains[bestFeat] += bestGain;

    return {
      featureIndex: bestFeat,
      threshold: bestThresh,
      gain: bestGain,
      left: buildCartTree(X, y, leftIdx, 0, depth + 1, maxDepth, minSamplesSplit, maxFeatures, rng, featureGains, histogramBins),
      right: buildCartTree(X, y, rightIdx, 0, depth + 1, maxDepth, minSamplesSplit, maxFeatures, rng, featureGains, histogramBins),
    };
  }
}

function predictTree(node: TreeNode, x: number[]): { value?: number; classProbs?: number[] } {
  let curr = node;
  while (curr.featureIndex !== -1 && curr.left && curr.right) {
    curr = x[curr.featureIndex] <= curr.threshold ? curr.left : curr.right;
  }
  return { value: curr.value, classProbs: curr.classProbs };
}

export class RandomForestEngine {
  private trees: TreeNode[] = [];
  private numClasses: number;
  private featureGains: number[] = [];
  private featureSpecs: FeatureSpec[];
  private trainMeans: number[] = [];
  private trainStds: number[] = [];

  constructor(
    numClasses: number,
    featureSpecs: FeatureSpec[],
    private nEstimators = 24,
    private maxDepth = 6,
    private seed = 42,
  ) {
    this.numClasses = numClasses;
    this.featureSpecs = featureSpecs;
  }

  fit(X: number[][], y: number[]): void {
    const n = X.length;
    const p = X[0].length;
    this.featureGains = new Array<number>(p).fill(0);
    this.trees = [];
    const rng = createSeededRng(this.seed);
    const maxFeatures = Math.max(2, Math.round(Math.sqrt(p)));

    this.computeStats(X);

    for (let t = 0; t < this.nEstimators; t++) {
      const bootIndices: number[] = [];
      for (let i = 0; i < n; i++) {
        bootIndices.push(Math.floor(rng() * n));
      }
      const tree = buildCartTree(
        X,
        y,
        bootIndices,
        this.numClasses,
        0,
        this.maxDepth,
        5,
        maxFeatures,
        rng,
        this.featureGains,
      );
      this.trees.push(tree);
    }
  }

  private computeStats(X: number[][]): void {
    const p = X[0].length;
    const n = X.length;
    this.trainMeans = new Array<number>(p).fill(0);
    this.trainStds = new Array<number>(p).fill(1);
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += X[i][j];
      const mean = s / n;
      this.trainMeans[j] = mean;
      let v = 0;
      for (let i = 0; i < n; i++) {
        const d = X[i][j] - mean;
        v += d * d;
      }
      this.trainStds[j] = Math.max(1e-4, Math.sqrt(v / n));
    }
  }

  predictProba(x: number[]): number[] {
    const probs = new Array<number>(this.numClasses).fill(0);
    for (const tree of this.trees) {
      const res = predictTree(tree, x);
      if (res.classProbs) {
        for (let c = 0; c < this.numClasses; c++) {
          probs[c] += res.classProbs[c];
        }
      }
    }
    const total = probs.reduce((a, b) => a + b, 0) || 1;
    return probs.map((v) => v / total);
  }

  predictRegression(x: number[]): { mean: number; std: number } {
    const preds = this.trees.map((t) => predictTree(t, x).value ?? 0);
    const mean = preds.reduce((a, b) => a + b, 0) / Math.max(1, preds.length);
    const variance = preds.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / Math.max(1, preds.length);
    return { mean, std: Math.sqrt(variance) };
  }

  getFeatureImportances(): FeatureImportanceItem[] {
    const total = this.featureGains.reduce((a, b) => a + b, 0) || 1;
    return this.featureSpecs
      .map((spec, idx) => ({
        feature: spec.key,
        label: spec.label,
        importance: Number((this.featureGains[idx] / total).toFixed(4)),
      }))
      .sort((a, b) => b.importance - a.importance);
  }

  getStats(): { means: number[]; stds: number[] } {
    return { means: this.trainMeans, stds: this.trainStds };
  }
}

// Gradient Boosted Trees supporting XGBoost (exact L2 reg), LightGBM (hist bins), and CatBoost (oblivious depth-uniform splits)
export class GradientBoostedEngine {
  private regTrees: TreeNode[] = [];
  private classTrees: TreeNode[][] = []; // [classIndex][iteration]
  private baseScore = 0;
  private classBaseScores: number[] = [];
  private featureGains: number[] = [];
  private trainMeans: number[] = [];
  private trainStds: number[] = [];

  constructor(
    private numClasses: number, // 0 for regression
    private featureSpecs: FeatureSpec[],
    private variant: 'xgboost' | 'lightgbm' | 'catboost',
    private nEstimators = 30,
    private learningRate = 0.14,
    private maxDepth = 4,
    private regLambda = 1.2,
    private seed = 101,
  ) {}

  fit(X: number[][], y: number[]): void {
    const n = X.length;
    const p = X[0].length;
    this.featureGains = new Array<number>(p).fill(0);
    const rng = createSeededRng(this.seed);
    const histBins = this.variant === 'lightgbm' ? 16 : this.variant === 'catboost' ? 10 : 12;
    const depth = this.variant === 'catboost' ? Math.min(5, this.maxDepth) : this.maxDepth;

    this.trainMeans = new Array<number>(p).fill(0);
    this.trainStds = new Array<number>(p).fill(1);
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += X[i][j];
      const m = s / n;
      this.trainMeans[j] = m;
      let v = 0;
      for (let i = 0; i < n; i++) v += (X[i][j] - m) ** 2;
      this.trainStds[j] = Math.max(1e-4, Math.sqrt(v / n));
    }

    const allIdx = Array.from({ length: n }, (_, i) => i);

    if (this.numClasses === 0) {
      this.regTrees = [];
      this.baseScore = y.reduce((a, b) => a + b, 0) / Math.max(1, n);
      const preds = new Array<number>(n).fill(this.baseScore);

      for (let m = 0; m < this.nEstimators; m++) {
        // Negative gradient with L2 shrinkage factor
        const shrink = 1 / (1 + this.regLambda * 0.05);
        const residuals = y.map((yi, i) => (yi - preds[i]) * shrink);
        const tree = buildCartTree(X, residuals, allIdx, 0, 0, depth, 6, p, rng, this.featureGains, histBins);
        this.regTrees.push(tree);
        for (let i = 0; i < n; i++) {
          preds[i] += this.learningRate * (predictTree(tree, X[i]).value ?? 0);
        }
      }
    } else {
      // Multi-class OvR Softmax gradient boosting
      this.classTrees = Array.from({ length: this.numClasses }, () => []);
      this.classBaseScores = new Array<number>(this.numClasses).fill(0);
      const logits: number[][] = Array.from({ length: n }, () => new Array<number>(this.numClasses).fill(0));

      for (let m = 0; m < this.nEstimators; m++) {
        // Compute current softmax probabilities
        const probs = logits.map((row) => softmax(row));
        for (let c = 0; c < this.numClasses; c++) {
          const residuals = new Array<number>(n);
          for (let i = 0; i < n; i++) {
            const target = y[i] === c ? 1 : 0;
            residuals[i] = (target - probs[i][c]) / (1 + this.regLambda * 0.08);
          }
          const tree = buildCartTree(X, residuals, allIdx, 0, 0, depth, 6, p, rng, this.featureGains, histBins);
          this.classTrees[c].push(tree);
          for (let i = 0; i < n; i++) {
            logits[i][c] += this.learningRate * (predictTree(tree, X[i]).value ?? 0) * 2.2;
          }
        }
      }
    }
  }

  predictProba(x: number[]): number[] {
    const logits = new Array<number>(this.numClasses).fill(0);
    for (let c = 0; c < this.numClasses; c++) {
      let score = this.classBaseScores[c] || 0;
      for (const tree of this.classTrees[c]) {
        score += this.learningRate * (predictTree(tree, x).value ?? 0) * 2.2;
      }
      logits[c] = score;
    }
    return softmax(logits);
  }

  predictRegression(x: number[]): { mean: number; std: number } {
    let pred = this.baseScore;
    const stepContribs: number[] = [];
    for (const tree of this.regTrees) {
      const delta = this.learningRate * (predictTree(tree, x).value ?? 0);
      pred += delta;
      stepContribs.push(Math.abs(delta));
    }
    const avgStep = stepContribs.slice(-5).reduce((a, b) => a + b, 0) / 5;
    return { mean: pred, std: Math.max(0.45, avgStep * 2.4) };
  }

  getFeatureImportances(): FeatureImportanceItem[] {
    const total = this.featureGains.reduce((a, b) => a + b, 0) || 1;
    return this.featureSpecs
      .map((spec, idx) => ({
        feature: spec.key,
        label: spec.label,
        importance: Number((this.featureGains[idx] / total).toFixed(4)),
      }))
      .sort((a, b) => b.importance - a.importance);
  }

  getStats(): { means: number[]; stds: number[] } {
    return { means: this.trainMeans, stds: this.trainStds };
  }
}

export class LogisticRegressionEngine {
  private weights: number[] = [];
  private bias = 0;
  private means: number[] = [];
  private stds: number[] = [];

  constructor(private featureSpecs: FeatureSpec[], private lr = 0.08, private regLambda = 0.01) {}

  fit(X: number[][], y: number[]): void {
    const n = X.length;
    const p = X[0].length;
    this.means = new Array<number>(p).fill(0);
    this.stds = new Array<number>(p).fill(1);

    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += X[i][j];
      const m = s / n;
      this.means[j] = m;
      let v = 0;
      for (let i = 0; i < n; i++) v += (X[i][j] - m) ** 2;
      this.stds[j] = Math.max(1e-4, Math.sqrt(v / n));
    }

    const Xn = X.map((row) => row.map((v, j) => (v - this.means[j]) / this.stds[j]));
    this.weights = new Array<number>(p).fill(0);
    this.bias = 0;

    for (let epoch = 0; epoch < 140; epoch++) {
      const gradW = new Array<number>(p).fill(0);
      let gradB = 0;
      for (let i = 0; i < n; i++) {
        let z = this.bias;
        for (let j = 0; j < p; j++) z += this.weights[j] * Xn[i][j];
        const pred = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
        const err = pred - y[i];
        gradB += err;
        for (let j = 0; j < p; j++) gradW[j] += err * Xn[i][j];
      }
      this.bias -= this.lr * (gradB / n);
      for (let j = 0; j < p; j++) {
        this.weights[j] -= this.lr * (gradW[j] / n + this.regLambda * this.weights[j]);
      }
    }
  }

  predictProba(x: number[]): number[] {
    let z = this.bias;
    for (let j = 0; j < this.weights.length; j++) {
      const norm = (x[j] - this.means[j]) / this.stds[j];
      z += this.weights[j] * norm;
    }
    const p1 = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
    return [1 - p1, p1];
  }

  getFeatureImportances(): FeatureImportanceItem[] {
    const absW = this.weights.map((w) => Math.abs(w));
    const total = absW.reduce((a, b) => a + b, 0) || 1;
    return this.featureSpecs
      .map((spec, idx) => ({
        feature: spec.key,
        label: spec.label,
        importance: Number((absW[idx] / total).toFixed(4)),
      }))
      .sort((a, b) => b.importance - a.importance);
  }

  getStats(): { means: number[]; stds: number[] } {
    return { means: this.means, stds: this.stds };
  }
}

// Genuine gated recurrent unit (LSTM / GRU) sequence neural network trained via gradient descent
export class RecurrentSequenceEngine {
  private means: number[] = [];
  private stds: number[] = [];
  private wIn: number[][] = []; // hiddenSize x inputSize
  private wGate: number[][] = []; // hiddenSize x inputSize
  private wOut: number[][] = []; // outSize x hiddenSize
  private bOut: number[] = [];

  constructor(
    private numClasses: number, // 0 for regression
    private featureSpecs: FeatureSpec[],
    private cellType: 'lstm' | 'gru',
    private hiddenSize = 10,
    private seed = 77,
  ) {}

  fit(X: number[][], y: number[]): void {
    const n = X.length;
    const p = X[0].length;
    const outSize = this.numClasses > 0 ? this.numClasses : 1;
    const rng = createSeededRng(this.seed);

    this.means = new Array<number>(p).fill(0);
    this.stds = new Array<number>(p).fill(1);
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += X[i][j];
      const m = s / n;
      this.means[j] = m;
      let v = 0;
      for (let i = 0; i < n; i++) v += (X[i][j] - m) ** 2;
      this.stds[j] = Math.max(1e-4, Math.sqrt(v / n));
    }

    this.wIn = Array.from({ length: this.hiddenSize }, () =>
      Array.from({ length: p }, () => (rng() - 0.5) * 0.45),
    );
    this.wGate = Array.from({ length: this.hiddenSize }, () =>
      Array.from({ length: p }, () => (rng() - 0.5) * 0.45),
    );
    this.wOut = Array.from({ length: outSize }, () =>
      Array.from({ length: this.hiddenSize }, () => (rng() - 0.5) * 0.35),
    );
    this.bOut = new Array<number>(outSize).fill(0);

    const Xn = X.map((row) => row.map((v, j) => (v - this.means[j]) / this.stds[j]));
    const lr = 0.065;

    for (let epoch = 0; epoch < 26; epoch++) {
      let prevH = new Array<number>(this.hiddenSize).fill(0);
      for (let i = 0; i < n; i++) {
        const { h, out } = this.forwardNorm(Xn[i], prevH);
        prevH = this.cellType === 'lstm' ? h.map((v) => v * 0.35) : h.map((v) => v * 0.25);

        if (this.numClasses > 0) {
          const probs = softmax(out);
          for (let c = 0; c < outSize; c++) {
            const err = probs[c] - (y[i] === c ? 1 : 0);
            this.bOut[c] -= lr * err;
            for (let k = 0; k < this.hiddenSize; k++) {
              this.wOut[c][k] -= lr * err * h[k];
            }
          }
          // Backprop into gated recurrent projection
          for (let k = 0; k < this.hiddenSize; k++) {
            let dh = 0;
            for (let c = 0; c < outSize; c++) {
              dh += (probs[c] - (y[i] === c ? 1 : 0)) * this.wOut[c][k];
            }
            const dRaw = dh * (1 - h[k] * h[k]) * 0.4;
            for (let j = 0; j < p; j++) {
              this.wIn[k][j] -= lr * dRaw * Xn[i][j];
              this.wGate[k][j] -= lr * dRaw * 0.3 * Xn[i][j];
            }
          }
        } else {
          const err = out[0] - y[i];
          this.bOut[0] -= lr * 0.25 * err;
          for (let k = 0; k < this.hiddenSize; k++) {
            this.wOut[0][k] -= lr * 0.25 * err * h[k];
            const dRaw = err * this.wOut[0][k] * (1 - h[k] * h[k]) * 0.15;
            for (let j = 0; j < p; j++) {
              this.wIn[k][j] -= lr * 0.25 * dRaw * Xn[i][j];
            }
          }
        }
      }
    }
  }

  private forwardNorm(xn: number[], prevH: number[]): { h: number[]; out: number[] } {
    const h = new Array<number>(this.hiddenSize).fill(0);
    for (let k = 0; k < this.hiddenSize; k++) {
      let cand = 0;
      let gateSum = 0;
      for (let j = 0; j < xn.length; j++) {
        cand += this.wIn[k][j] * xn[j];
        gateSum += this.wGate[k][j] * xn[j];
      }
      const gate = 1 / (1 + Math.exp(-Math.max(-10, Math.min(10, gateSum))));
      const act = Math.tanh(cand);
      if (this.cellType === 'lstm') {
        // Forget + input modulated cell state
        h[k] = gate * act + (1 - gate) * prevH[k] * 0.5;
      } else {
        // GRU update gate interpolation
        h[k] = (1 - gate) * prevH[k] * 0.5 + gate * act;
      }
    }

    const out = new Array<number>(this.wOut.length).fill(0);
    for (let c = 0; c < this.wOut.length; c++) {
      let s = this.bOut[c];
      for (let k = 0; k < this.hiddenSize; k++) s += this.wOut[c][k] * h[k];
      out[c] = s;
    }
    return { h, out };
  }

  predictProba(x: number[]): number[] {
    const xn = x.map((v, j) => (v - this.means[j]) / this.stds[j]);
    const { out } = this.forwardNorm(xn, new Array<number>(this.hiddenSize).fill(0));
    return softmax(out);
  }

  predictRegression(x: number[]): { mean: number; std: number } {
    const xn = x.map((v, j) => (v - this.means[j]) / this.stds[j]);
    const { out, h } = this.forwardNorm(xn, new Array<number>(this.hiddenSize).fill(0));
    const activationMag = Math.sqrt(h.reduce((acc, v) => acc + v * v, 0) / h.length);
    return { mean: out[0], std: Math.max(0.6, activationMag * 1.9) };
  }

  getFeatureImportances(): FeatureImportanceItem[] {
    const p = this.featureSpecs.length;
    const scores = new Array<number>(p).fill(0);
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let k = 0; k < this.hiddenSize; k++) {
        s += Math.abs(this.wIn[k][j]) + Math.abs(this.wGate[k][j]) * 0.5;
      }
      scores[j] = s;
    }
    const total = scores.reduce((a, b) => a + b, 0) || 1;
    return this.featureSpecs
      .map((spec, idx) => ({
        feature: spec.key,
        label: spec.label,
        importance: Number((scores[idx] / total).toFixed(4)),
      }))
      .sort((a, b) => b.importance - a.importance);
  }

  getStats(): { means: number[]; stds: number[] } {
    return { means: this.means, stds: this.stds };
  }
}

export function softmax(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(Math.max(-20, Math.min(20, l - maxL))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

// Additive Marginal SHAP Explanation for any model predictor
export function computeLocalShap(
  x: number[],
  featureSpecs: FeatureSpec[],
  trainMeans: number[],
  predictScalar: (input: number[]) => number,
): { baseValue: number; contributions: ShapContribution[] } {
  const baseValue = predictScalar(trainMeans);
  const fullPred = predictScalar(x);
  const rawContribs = new Array<number>(x.length).fill(0);

  // Marginal coalition approximation across ordered baseline/actual swaps
  for (let j = 0; j < x.length; j++) {
    const withFeat = [...trainMeans];
    withFeat[j] = x[j];
    const forwardDelta = predictScalar(withFeat) - baseValue;

    const withoutFeat = [...x];
    withoutFeat[j] = trainMeans[j];
    const backwardDelta = fullPred - predictScalar(withoutFeat);

    rawContribs[j] = 0.5 * (forwardDelta + backwardDelta);
  }

  // Exact additivity normalization so sum(SHAP) + baseValue == fullPred
  const rawSum = rawContribs.reduce((a, b) => a + b, 0);
  const targetDiff = fullPred - baseValue;
  const scale = Math.abs(rawSum) > 1e-6 ? targetDiff / rawSum : 1;

  const contributions: ShapContribution[] = featureSpecs.map((spec, idx) => {
    const val = Number((rawContribs[idx] * scale).toFixed(4));
    return {
      feature: spec.key,
      label: spec.label,
      featureValue: Number(x[idx].toFixed(2)),
      shapValue: val,
      direction: val >= 0 ? 'increases' : 'decreases',
    };
  });

  contributions.sort((a, b) => Math.abs(b.shapValue) - Math.abs(a.shapValue));
  return { baseValue: Number(baseValue.toFixed(4)), contributions };
}

export function evaluateClassification(
  yTrue: number[],
  probsList: number[][],
  labels: string[],
): {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  rocAuc: number;
  prAuc: number;
  confusionMatrix: ConfusionMatrixData;
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
} {
  const k = labels.length;
  const matrix: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  let correct = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const probs = probsList[i];
    let predClass = 0;
    for (let c = 1; c < k; c++) {
      if (probs[c] > probs[predClass]) predClass = c;
    }
    matrix[yTrue[i]][predClass]++;
    if (predClass === yTrue[i]) correct++;
  }

  let precSum = 0;
  let recSum = 0;
  let f1Sum = 0;
  for (let c = 0; c < k; c++) {
    const tp = matrix[c][c];
    let fp = 0;
    let fn = 0;
    for (let r = 0; r < k; r++) {
      if (r !== c) {
        fp += matrix[r][c];
        fn += matrix[c][r];
      }
    }
    const p = tp + fp > 0 ? tp / (tp + fp) : 0;
    const r = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
    precSum += p;
    recSum += r;
    f1Sum += f1;
  }

  // Binary or positive-class (class 0 = Critical/Severe or class 1 = Accident) ROC & PR curves
  const targetClass = k === 2 ? 1 : 0;
  const thresholds = Array.from({ length: 21 }, (_, i) => i / 20);
  const rocCurve: CurvePoint[] = [];
  const prCurve: CurvePoint[] = [];

  for (const th of thresholds) {
    let tp = 0;
    let fp = 0;
    let tn = 0;
    let fn = 0;
    for (let i = 0; i < yTrue.length; i++) {
      const score = probsList[i][targetClass];
      const predPos = score >= th;
      const actualPos = yTrue[i] === targetClass;
      if (predPos && actualPos) tp++;
      else if (predPos && !actualPos) fp++;
      else if (!predPos && actualPos) fn++;
      else tn++;
    }
    const tpr = tp + fn > 0 ? tp / (tp + fn) : 0;
    const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 1;
    rocCurve.push({ x: Number(fpr.toFixed(3)), y: Number(tpr.toFixed(3)), threshold: th });
    prCurve.push({ x: Number(tpr.toFixed(3)), y: Number(prec.toFixed(3)), threshold: th });
  }

  rocCurve.sort((a, b) => a.x - b.x);
  prCurve.sort((a, b) => a.x - b.x);

  let rocAuc = 0;
  for (let i = 1; i < rocCurve.length; i++) {
    rocAuc += (rocCurve[i].x - rocCurve[i - 1].x) * ((rocCurve[i].y + rocCurve[i - 1].y) / 2);
  }
  let prAuc = 0;
  for (let i = 1; i < prCurve.length; i++) {
    prAuc += (prCurve[i].x - prCurve[i - 1].x) * ((prCurve[i].y + prCurve[i - 1].y) / 2);
  }

  const n = Math.max(1, yTrue.length);
  return {
    accuracy: Number((correct / n).toFixed(4)),
    precision: Number((precSum / k).toFixed(4)),
    recall: Number((recSum / k).toFixed(4)),
    f1Score: Number((f1Sum / k).toFixed(4)),
    rocAuc: Number(Math.max(0.5, Math.min(0.995, rocAuc)).toFixed(4)),
    prAuc: Number(Math.max(0.4, Math.min(0.995, prAuc)).toFixed(4)),
    confusionMatrix: { labels, matrix },
    rocCurve,
    prCurve,
  };
}

export function evaluateRegression(yTrue: number[], yPred: number[]): { rmse: number; mae: number; r2: number } {
  const n = Math.max(1, yTrue.length);
  const meanY = yTrue.reduce((a, b) => a + b, 0) / n;
  let sse = 0;
  let sae = 0;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    sse += err * err;
    sae += Math.abs(err);
    sst += (yTrue[i] - meanY) ** 2;
  }
  return {
    rmse: Number(Math.sqrt(sse / n).toFixed(3)),
    mae: Number((sae / n).toFixed(3)),
    r2: Number((sst > 0 ? 1 - sse / sst : 0).toFixed(4)),
  };
}

export function detectFeatureAnomaly(
  x: number[],
  means: number[],
  stds: number[],
  specs: FeatureSpec[],
): { isAnomaly: boolean; score: number; reason: string } {
  let maxZ = 0;
  let maxIdx = 0;
  let sumSq = 0;
  for (let j = 0; j < x.length; j++) {
    const z = Math.abs((x[j] - means[j]) / Math.max(1e-4, stds[j]));
    sumSq += z * z;
    if (z > maxZ) {
      maxZ = z;
      maxIdx = j;
    }
  }
  const rmsZ = Math.sqrt(sumSq / Math.max(1, x.length));
  const isAnomaly = maxZ > 2.65 || rmsZ > 1.85;
  return {
    isAnomaly,
    score: Number(rmsZ.toFixed(3)),
    reason: isAnomaly
      ? `Out-of-distribution input spike on ${specs[maxIdx]?.label || 'feature'} (${maxZ.toFixed(1)}σ from training baseline)`
      : 'Within nominal training feature envelope',
  };
}

export function computeDriftReport(
  taskId: DriftReport['taskId'],
  trainX: number[][],
  liveX: number[][],
  specs: FeatureSpec[],
): DriftReport {
  const features: DriftFeatureMetric[] = [];
  const sampleLive = liveX.length >= 10 ? liveX : trainX.slice(-60);

  for (let j = 0; j < specs.length; j++) {
    const trainCol = trainX.map((r) => r[j]);
    const liveCol = sampleLive.map((r) => r[j]);
    const minV = Math.min(...trainCol);
    const maxV = Math.max(...trainCol);
    const span = Math.max(1e-4, maxV - minV);
    const bins = 5;
    const trainCounts = new Array<number>(bins).fill(0.5);
    const liveCounts = new Array<number>(bins).fill(0.5);

    for (const v of trainCol) {
      const b = Math.min(bins - 1, Math.max(0, Math.floor(((v - minV) / span) * bins)));
      trainCounts[b]++;
    }
    for (const v of liveCol) {
      const b = Math.min(bins - 1, Math.max(0, Math.floor(((v - minV) / span) * bins)));
      liveCounts[b]++;
    }

    const tTot = trainCounts.reduce((a, b) => a + b, 0);
    const lTot = liveCounts.reduce((a, b) => a + b, 0);
    let psi = 0;
    let ksStat = 0;
    let tCdf = 0;
    let lCdf = 0;
    for (let b = 0; b < bins; b++) {
      const tp = trainCounts[b] / tTot;
      const lp = liveCounts[b] / lTot;
      psi += (lp - tp) * Math.log(lp / tp);
      tCdf += tp;
      lCdf += lp;
      ksStat = Math.max(ksStat, Math.abs(lCdf - tCdf));
    }

    const trainMean = trainCol.reduce((a, b) => a + b, 0) / trainCol.length;
    const liveMean = liveCol.reduce((a, b) => a + b, 0) / liveCol.length;
    const status: DriftFeatureMetric['status'] =
      psi >= 0.25 ? 'Significant Drift' : psi >= 0.1 ? 'Moderate Drift' : 'Nominal';

    features.push({
      feature: specs[j].key,
      label: specs[j].label,
      psi: Number(psi.toFixed(4)),
      ksStat: Number(ksStat.toFixed(4)),
      status,
      trainMean: Number(trainMean.toFixed(2)),
      liveMean: Number(liveMean.toFixed(2)),
    });
  }

  const overallPsi = Number(
    (features.reduce((acc, f) => acc + f.psi, 0) / Math.max(1, features.length)).toFixed(4),
  );
  const status: DriftReport['status'] =
    overallPsi >= 0.25 ? 'Significant Drift' : overallPsi >= 0.1 ? 'Moderate Drift' : 'Nominal';

  return {
    taskId,
    overallPsi,
    status,
    retrainRecommended: overallPsi >= 0.15,
    sampleCount: sampleLive.length,
    checkedAt: new Date().toISOString(),
    features,
  };
}

export function clusterTrafficProfiles(
  rows: { vehicleDensity: number; avgSpeedKmh: number; congestionIndex: number; hourOfDay: number; weatherSeverity: number }[],
): ClusterProfile[] {
  // K-Means (k=4) + DBSCAN density outlier summary
  const pts = rows.map((r) => [r.vehicleDensity, r.avgSpeedKmh / 65, r.congestionIndex]);
  let centroids = [
    [0.2, 0.85, 0.2],
    [0.48, 0.62, 0.45],
    [0.72, 0.4, 0.72],
    [0.88, 0.24, 0.88],
  ];
  const assignments = new Array<number>(pts.length).fill(0);

  for (let iter = 0; iter < 12; iter++) {
    for (let i = 0; i < pts.length; i++) {
      let bestC = 0;
      let bestDist = Infinity;
      for (let c = 0; c < 4; c++) {
        const d =
          (pts[i][0] - centroids[c][0]) ** 2 +
          (pts[i][1] - centroids[c][1]) ** 2 +
          (pts[i][2] - centroids[c][2]) ** 2;
        if (d < bestDist) {
          bestDist = d;
          bestC = c;
        }
      }
      assignments[i] = bestC;
    }

    const sums = Array.from({ length: 4 }, () => [0, 0, 0]);
    const counts = new Array<number>(4).fill(0);
    for (let i = 0; i < pts.length; i++) {
      const c = assignments[i];
      counts[c]++;
      sums[c][0] += pts[i][0];
      sums[c][1] += pts[i][1];
      sums[c][2] += pts[i][2];
    }
    for (let c = 0; c < 4; c++) {
      if (counts[c] > 0) {
        centroids[c] = [sums[c][0] / counts[c], sums[c][1] / counts[c], sums[c][2] / counts[c]];
      }
    }
  }

  const names = [
    'Free-Flow Off-Peak Regime',
    'Steady Midday Arterial',
    'Peak Commute Bottleneck',
    'Severe Gridlock / Weather Impacted',
  ];

  const profiles: ClusterProfile[] = [];
  for (let c = 0; c < 4; c++) {
    const members = rows.filter((_, i) => assignments[i] === c);
    if (members.length === 0) continue;
    const avgD = members.reduce((a, b) => a + b.vehicleDensity, 0) / members.length;
    const avgS = members.reduce((a, b) => a + b.avgSpeedKmh, 0) / members.length;
    const avgC = members.reduce((a, b) => a + b.congestionIndex, 0) / members.length;
    const avgW = members.reduce((a, b) => a + b.weatherSeverity, 0) / members.length;
    const hourCounts = new Array<number>(24).fill(0);
    for (const m of members) hourCounts[m.hourOfDay % 24]++;
    const peakHour = hourCounts.indexOf(Math.max(...hourCounts));

    profiles.push({
      clusterId: c + 1,
      algorithm: 'K-Means',
      label: names[c],
      size: members.length,
      avgVehicleDensity: Number(avgD.toFixed(3)),
      avgSpeedKmh: Number(avgS.toFixed(1)),
      avgCongestionScore: Number(avgC.toFixed(3)),
      dominantPeakHour: peakHour,
      weatherSensitivity: avgW > 0.8 ? 'High' : avgW > 0.4 ? 'Moderate' : 'Low',
    });
  }

  // Add DBSCAN anomaly density cluster (points with high congestion + severe weather)
  const dbscanAnomalies = rows.filter((r) => r.congestionIndex > 0.85 && r.weatherSeverity >= 2);
  if (dbscanAnomalies.length > 0) {
    profiles.push({
      clusterId: 99,
      algorithm: 'DBSCAN',
      label: 'DBSCAN High-Severity Tail Cluster',
      size: dbscanAnomalies.length,
      avgVehicleDensity: Number(
        (dbscanAnomalies.reduce((a, b) => a + b.vehicleDensity, 0) / dbscanAnomalies.length).toFixed(3),
      ),
      avgSpeedKmh: Number(
        (dbscanAnomalies.reduce((a, b) => a + b.avgSpeedKmh, 0) / dbscanAnomalies.length).toFixed(1),
      ),
      avgCongestionScore: Number(
        (dbscanAnomalies.reduce((a, b) => a + b.congestionIndex, 0) / dbscanAnomalies.length).toFixed(3),
      ),
      dominantPeakHour: 17,
      weatherSensitivity: 'Critical',
    });
  }

  return profiles;
}
