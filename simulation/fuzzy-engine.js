/**
 * Pure JavaScript Mamdani & First-Order Sugeno Fuzzy Inference Engine
 * Mirrors project/app.py (Min T-Norm, Min Implication, Max Aggregation, Centroid / Weighted Average).
 */
(function (global) {
  'use strict';

  function evalMF(x, mfType, params) {
    const [a, b, c, d] = mfType === 'tri'
      ? [params[0], params[1], params[1], params[2]]
      : params;
    const left = b === a ? 1.0 : (x <= b ? (x - a) / (b - a) : 1.0);
    const right = d === c ? 1.0 : (x >= c ? (d - x) / (d - c) : 1.0);
    return Math.max(0.0, Math.min(1.0, Math.min(left, right)));
  }

  class CCPPFuzzyEngine {
    constructor(modelData) {
      this.data = modelData;
      this.mfConfig = modelData.mfConfig;
      this.ruleGrid = modelData.ruleGrid;
      this.mamdaniConsequents = modelData.mamdaniConsequents;
      this.sugenoParams = modelData.sugenoParams;

      const peCfg = this.mfConfig.PE;
      this.outputTerms = Object.keys(peCfg.terms);
      this.peMin = peCfg.universe[0];
      this.peMax = peCfg.universe[1];
      this.peMid = (this.peMin + this.peMax) / 2;

      // 500-point grid matching np.linspace(pe_min, pe_max, 500)
      this.gridSize = 500;
      this.yGrid = new Float64Array(this.gridSize);
      const step = (this.peMax - this.peMin) / (this.gridSize - 1);
      for (let i = 0; i < this.gridSize; i++) {
        this.yGrid[i] = this.peMin + i * step;
      }

      this.outMfGrid = this.outputTerms.map((term) => {
        const [type, params] = peCfg.terms[term];
        const arr = new Float64Array(this.gridSize);
        for (let i = 0; i < this.gridSize; i++) {
          arr[i] = evalMF(this.yGrid[i], type, params);
        }
        return arr;
      });

      this.termToIdx = {};
      this.outputTerms.forEach((t, idx) => {
        this.termToIdx[t] = idx;
      });
    }

    evaluateInputMemberships(at, ap, rh) {
      const result = {};
      const values = { AT: at, AP: ap, RH: rh };
      for (const col of ['AT', 'AP', 'RH']) {
        const terms = this.mfConfig[col].terms;
        result[col] = {};
        for (const [term, [type, params]] of Object.entries(terms)) {
          result[col][term] = evalMF(values[col], type, params);
        }
      }
      return result;
    }

    infer(at, ap, rh) {
      const memberships = this.evaluateInputMemberships(at, ap, rh);

      // Compute 27 antecedent firing strengths
      const weights = new Float64Array(this.ruleGrid.length);
      let weightSum = 0;
      for (let i = 0; i < this.ruleGrid.length; i++) {
        const [tAt, tAp, tRh] = this.ruleGrid[i];
        const w = Math.min(
          memberships.AT[tAt],
          memberships.AP[tAp],
          memberships.RH[tRh]
        );
        weights[i] = w;
        weightSum += w;
      }

      // --- Mamdani Inference ---
      const tM0 = performance.now();
      const alpha = new Float64Array(this.outputTerms.length);
      for (let r = 0; r < this.ruleGrid.length; r++) {
        const dIdx = this.termToIdx[this.mamdaniConsequents[r]];
        if (weights[r] > alpha[dIdx]) {
          alpha[dIdx] = weights[r];
        }
      }

      const aggregated = new Float64Array(this.gridSize);
      let num = 0;
      let den = 0;
      for (let i = 0; i < this.gridSize; i++) {
        let maxVal = 0;
        for (let t = 0; t < this.outputTerms.length; t++) {
          const clipped = Math.min(alpha[t], this.outMfGrid[t][i]);
          if (clipped > maxVal) maxVal = clipped;
        }
        aggregated[i] = maxVal;
        num += maxVal * this.yGrid[i];
        den += maxVal;
      }
      const mamdaniPe = den > 1e-9 ? num / den : this.peMid;
      const mamdaniMs = performance.now() - tM0;

      // --- Sugeno Inference ---
      const tS0 = performance.now();
      let sugenoPe = this.peMid;
      const ruleOutputs = new Float64Array(this.ruleGrid.length);
      if (weightSum > 1e-9) {
        let sSum = 0;
        for (let r = 0; r < this.ruleGrid.length; r++) {
          const [p, q, k, s] = this.sugenoParams[r];
          const out = p * at + q * ap + k * rh + s;
          ruleOutputs[r] = out;
          sSum += (weights[r] / weightSum) * out;
        }
        sugenoPe = sSum;
      } else {
        for (let r = 0; r < this.ruleGrid.length; r++) {
          const [p, q, k, s] = this.sugenoParams[r];
          ruleOutputs[r] = p * at + q * ap + k * rh + s;
        }
      }
      const sugenoMs = performance.now() - tS0;

      // Active rules breakdown for UI
      const activeRules = [];
      for (let r = 0; r < this.ruleGrid.length; r++) {
        if (weights[r] > 1e-4) {
          activeRules.push({
            ruleNo: r + 1,
            antecedents: this.ruleGrid[r],
            weight: weights[r],
            normWeight: weightSum > 1e-9 ? weights[r] / weightSum : 0,
            mamdaniTerm: this.mamdaniConsequents[r],
            sugenoOut: ruleOutputs[r],
          });
        }
      }
      activeRules.sort((a, b) => b.weight - a.weight);

      return {
        inputs: { at, ap, rh },
        memberships,
        mamdani: {
          pe: mamdaniPe,
          alpha: Array.from(alpha),
          aggregated,
          timeMs: mamdaniMs,
        },
        sugeno: {
          pe: sugenoPe,
          timeMs: sugenoMs,
        },
        activeRules,
      };
    }
  }

  global.FuzzyEngine = {
    evalMF,
    CCPPFuzzyEngine,
  };
})(window);
